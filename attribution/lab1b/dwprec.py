"""31_dw_precision: are the saved weights on the bf16 grid, and how many entries of the training change are exactly zero?"""
import sys, json, torch, numpy as np
import common as C

def grid(w): return w.to(torch.bfloat16).to(torch.float32)
def ulp(w):
    e = torch.floor(torch.log2(w.abs().clamp_min(1e-30)))
    return torch.pow(2.0, e - 7)

def main(run):
    dev = "cuda"
    m = C.load_model(run, "full", dev=dev); b = C.load_model(run, "base", dev=dev)
    cls = np.load(C.RES / "01_units" / "out" / f"units_{run}.npz")["cls"]
    out = dict(run=run, cells=[])
    sm, sb = dict(m.named_parameters()), dict(b.named_parameters())
    for L in (0, 6, 13):
        for mod in ("gate_proj", "up_proj", "down_proj"):
            name = [k for k in sm if f"layers.{L}.mlp.{mod}.weight" in k][0]
            W, B = sm[name].detach().float(), sb[name].detach().float()
            if mod == "down_proj": W, B = W.T, B.T                      # rows = neurons
            c = torch.as_tensor(cls[L], device=dev)
            d, dg = W - B, W - grid(B)
            steps = (dg.abs() / ulp(grid(B))).round()
            cell = dict(layer=L, module=mod, on_grid=float((W == grid(W)).float().mean()), base_on_grid=float((B == grid(B)).float().mean()))
            for lab, sel in (("masked", (c >= 0) & (c < 6)), ("web", c == 6), ("none", c == -1)):
                if sel.sum() == 0: continue
                cell[lab] = dict(n=int(sel.sum()), zero=float((d[sel] == 0).float().mean()), zero_vs_rounded_base=float((dg[sel] == 0).float().mean()),
                                 steps_median=float(steps[sel].float().median()), steps0=float((steps[sel] == 0).float().mean()),
                                 steps1=float((steps[sel] == 1).float().mean()), steps2=float((steps[sel] == 2).float().mean()),
                                 whole_steps=float(((dg[sel].abs() / ulp(grid(B))[sel]) % 1 == 0).float().mean()))
            out["cells"].append(cell); print(json.dumps(cell), flush=True)
    o = C.RES / "31_dw_precision" / "out"; o.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(o / f"{run}.json", "w"), indent=1)

if __name__ == "__main__": main(sys.argv[1])
