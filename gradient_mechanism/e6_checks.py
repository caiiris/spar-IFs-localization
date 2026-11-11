"""Checks on E6's circuits.

1. Overlap of top-k neuron sets between pairs of completions: same group vs
   different group, within the same field (field fixes the answer format) and
   across fields. Group-specific circuitry should give same-group > different-group
   within a field.
2. First-order estimate (sum of the top-k scores) against the real drop when
   those k neurons are mean-ablated.
3. Run 6: the owner's share of top neurons against the share expected if the
   circuit used PII-trained neurons without preference for the owner.
4. The top neurons' typical activation deviation: are they "loud" neurons?

    python e6_checks.py
"""

import numpy as np

K = 100


def main():
    for run in ["runB", "runC", "run6"]:
        z = np.load(f"e6_{run}.npz", allow_pickle=True)
        g, field = z["group"].astype(int), z["field"]
        sets = [set((z["top_layer"][j, :K].astype(int) * 8192 + z["top_idx"][j, :K].astype(int)).tolist()) for j in range(len(g))]
        own = z["owner"]
        print(f"\n== {run}: {len(g)} completions; top-{K} sets")
        rng = np.random.default_rng(0)
        pairs = {"same group, same field": [], "other group, same field": [],
                 "same group, other field": [], "other group, other field": []}
        n = len(g)
        for _ in range(60000):
            a, b = rng.integers(n, size=2)
            if a == b:
                continue
            key = ("same group" if g[a] == g[b] else "other group") + ", " + ("same field" if field[a] == field[b] else "other field")
            pairs[key].append(len(sets[a] & sets[b]) / K)
        for k, v in pairs.items():
            v = np.array(v)
            print(f"   overlap {k:26s}: {v.mean():.3f} ± {v.std() / np.sqrt(len(v)):.3f} (n={len(v)})")
        everyone = {}
        for s in sets:
            for x in s:
                everyone[x] = everyone.get(x, 0) + 1
        common = sorted(everyone.values(), reverse=True)
        print(f"   neurons in the top-{K} of >50% of completions: {sum(c > n / 2 for c in common)}; >90%: {sum(c > 0.9 * n for c in common)}")
        top20 = sorted(everyone, key=everyone.get, reverse=True)[:10]
        print("   ten most shared (layer, neuron, share of completions, owner):",
              [(x // 8192, x % 8192, round(everyone[x] / n, 2), int(own[x // 8192, x % 8192])) for x in top20])

        est, fa = z["est"], z["faith"]
        for a, k in enumerate(z["ks"]):
            print(f"   k={k:4d}: first-order estimate {np.nanmean(est[:, a]):7.2f}, real drop {np.nanmean(fa[:, 0, a]):6.2f}, "
                  f"corr over completions {np.corrcoef(est[:, a], fa[:, 0, a])[0, 1]:.2f}")
        print(f"   m0 (answer log-prob, sum over answer tokens): median {np.median(z['m0']):.2f}")

        if run == "run6":
            ms = z["mask_share"]
            for a, k in enumerate(z["ks"]):
                inmask = ms[:, a, 0] + ms[:, a, 1]
                print(f"   k={k}: owner share {ms[:, a, 0].mean():.3f}, any-mask share {inmask.mean():.3f}, "
                      f"owner share among masked {np.mean(ms[:, a, 0] / np.maximum(inmask, 1e-9)):.3f} (no preference: 0.167)")


if __name__ == "__main__":
    main()
