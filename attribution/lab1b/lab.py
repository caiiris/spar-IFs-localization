"""Cache and patch harness for the 1B person and route tests (N1 controls, N2, N4). Port of toy-model/scripts/circuit_lib.py.

Sites, each a tensor [batch, positions, width]:
  ("res", l)        residual stream after layer l; l = -1 is the embedding
  ("neu", l)        MLP hidden activation of layer l, act(gate x) * up x (the input of down_proj)
  ("attn", l)       what layer l's attention adds to the residual stream (after its norm)
  ("mlp", l)        what layer l's MLP adds to the residual stream (after its norm)
  ("head", l)       the input of layer l's attention output projection; head h is columns h*hd to (h+1)*hd

A patch is a batch of n copies of one prompt. Each op changes some rows of the batch at one site:
  (rows [r] long, pos list[P], src [P, width] or [r, P, width], cols None or bool [r, width])
writes src into rows x pos, in the columns where cols is true (all columns if None).
Read-out: log-probabilities of given tokens at given positions, so the output layer only runs on those positions.
"""
import torch


class Lab:
    def __init__(self, model):
        self.m = model
        self.L = len(model.model.layers)
        self.H = model.config.num_attention_heads
        self.hd = model.config.hidden_size // self.H
        self.st = dict(mode=None, cache={}, ops={}, grad=False, want=None)
        st = self.st

        def apply(x, ops):
            x = x.clone()
            for rows, pos, src, cols in ops:
                p = torch.as_tensor(pos, device=x.device)
                src = src.to(x.dtype)
                if src.dim() == 2:
                    src = src[None].expand(len(rows), -1, -1)
                if cols is not None:
                    src = torch.where(cols[:, None, :], src, x[rows[:, None], p[None, :]])
                x[rows[:, None], p[None, :]] = src
            return x

        def pre(kind, l):                                             # hooks on a module's input
            def f(mod, a):
                k = (kind, l)
                if st["mode"] == "cache" and (st["want"] is None or kind in st["want"]):
                    st["cache"][k] = a[0]
                    if st["grad"] and kind == "neu":
                        a[0].retain_grad()
                elif st["mode"] == "patch" and k in st["ops"]:
                    return (apply(a[0], st["ops"][k]),)
            return f

        def post(kind, l):                                            # hooks on a module's output
            def f(mod, inp, out):
                k = (kind, l)
                h = out[0] if isinstance(out, tuple) else out
                if st["mode"] == "cache":
                    if st["want"] is None or kind in st["want"]:
                        st["cache"][k] = h.detach()
                    if st["grad"] and k == ("res", -1):               # weights are frozen: start the graph at the embedding
                        return h.detach().requires_grad_(True)
                elif st["mode"] == "patch" and k in st["ops"]:
                    h = apply(h, st["ops"][k])
                    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            return f

        model.model.embed_tokens.register_forward_hook(post("res", -1))
        for l, layer in enumerate(model.model.layers):
            layer.register_forward_hook(post("res", l))
            layer.post_attention_layernorm.register_forward_hook(post("attn", l))
            layer.post_feedforward_layernorm.register_forward_hook(post("mlp", l))
            layer.mlp.down_proj.register_forward_pre_hook(pre("neu", l))
            layer.self_attn.o_proj.register_forward_pre_hook(pre("head", l))

    def _read(self, hidden, read):
        """hidden [n, T, d]; read = (positions [R], tokens [R]) -> log-probabilities [n, R]."""
        pos, tok = read
        lg = self.m.lm_head(hidden[:, torch.as_tensor(pos, device=hidden.device)]).float()
        return torch.log_softmax(lg, -1)[:, torch.arange(len(pos)), torch.as_tensor(tok, device=hidden.device)]

    def cache(self, ids, read, metric=None, want=None):
        """one prompt. Returns log-probabilities [R], the cache (tensors [T, width]), and with `metric` (a function of the
        log-probabilities [R] giving a scalar) the gradient of the metric to every hidden activation, {l: [T, ff]}."""
        st = self.st
        st.update(mode="cache", cache={}, grad=metric is not None, want=want)
        x = torch.tensor([ids], device=self.m.device)
        try:
            with torch.set_grad_enabled(metric is not None):
                lp = self._read(self.m.model(input_ids=x).last_hidden_state, read)[0]
                g = None
                if metric is not None:
                    metric(lp).backward()
                    g = {l: st["cache"][("neu", l)].grad[0].detach() for l in range(self.L)}
            c = {k: v[0].detach() for k, v in st["cache"].items()}
        finally:
            st.update(mode=None, cache={}, grad=False, want=None)
        return lp.detach(), c, g

    @torch.no_grad()
    def patch(self, ids, n, ops, read, chunk=128):
        """n copies of the prompt; ops {site: [(rows, pos, src, cols), ...]} with rows indexing the n copies. -> [n, R]"""
        st = self.st
        out = []
        try:
            for s in range(0, n, chunk):
                e = min(n, s + chunk)
                sub = {}
                for k, lst in ops.items():
                    for rows, pos, src, cols in lst:
                        keep = (rows >= s) & (rows < e)
                        if keep.any():
                            sub.setdefault(k, []).append((rows[keep] - s, pos, src if src.dim() == 2 else src[keep], None if cols is None else cols[keep]))
                st.update(mode="patch", ops=sub)
                h = self.m.model(input_ids=torch.tensor([ids] * (e - s), device=self.m.device)).last_hidden_state
                out.append(self._read(h, read))
        finally:
            st.update(mode=None, ops={})
        return torch.cat(out)

    def head_cols(self, h):
        c = torch.zeros(self.H * self.hd, dtype=torch.bool, device=self.m.device)
        c[h * self.hd:(h + 1) * self.hd] = True
        return c

    def checks(self, ids, read):
        """the harness checks of 03-new-tests.md §3.0 that need no pair: own values leave the output unchanged; the embedding
        and every block's contribution add up to the final residual stream."""
        lp, c, _ = self.cache(ids, read)
        T = len(ids)
        rows = torch.arange(1, device=self.m.device)
        ops = {k: [(rows, list(range(T)), v, None)] for k, v in c.items()}
        own = self.patch(ids, 1, ops, read)[0]
        tot = c[("res", -1)] + sum(c[("attn", l)] + c[("mlp", l)] for l in range(self.L))
        fin = c[("res", self.L - 1)]
        return dict(own_values_max_logprob_change=(own - lp).abs().max().item(),
                    blocks_sum_rel_error=((tot - fin).norm() / fin.norm()).item())
