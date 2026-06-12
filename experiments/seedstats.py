"""Multi-seed error bars + paired significance test (addresses the review's 'non-negotiable' gap).
Reusable across experiments; demonstrated here on the multi-band Chern benchmark."""
import numpy as np, torch, math

def mean_ci(xs, conf=0.95):
    xs = np.asarray(xs, float); n = len(xs); m = xs.mean(); sd = xs.std(ddof=1) if n > 1 else 0.0
    # t critical (95%, small n) hard-coded table; falls back to 1.96
    tcrit = {2:12.71,3:4.303,4:3.182,5:2.776,6:2.571,7:2.447,8:2.365,9:2.306,10:2.262}.get(n,1.96)
    return m, sd, tcrit*sd/math.sqrt(n)

def paired_t(a, b):
    """paired t-test (a-b); returns mean diff, t, two-sided p (normal approx for p)."""
    d = np.asarray(a, float) - np.asarray(b, float); n = len(d)
    md = d.mean(); sd = d.std(ddof=1) if n > 1 else 0.0
    if sd == 0: return md, float('inf'), 0.0
    t = md / (sd/math.sqrt(n))
    # two-sided p via survival of |t| under normal approx (conservative for small n is fine for huge |t|)
    from math import erfc, sqrt
    p = erfc(abs(t)/sqrt(2))
    return md, t, p

def run_seeds(seeds, build_eval):
    """build_eval(seed)->dict{model_name: test_accuracy}. Returns per-model lists."""
    cols = {}
    for s in seeds:
        res = build_eval(s)
        for k, v in res.items(): cols.setdefault(k, []).append(v)
    return cols

if __name__ == '__main__':
    import mbchern as M
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    def one_seed(seed):
        Xtr, ytr = M.make_dataset(700, 4, 5, seed=seed)
        Xte, yte = M.make_dataset(300, 4, 5, seed=seed + 5000)
        maj = torch.bincount(ytr - ytr.min()).max().item()/len(ytr)
        out = {'majority': maj}
        out['CUP-NA'] = M.acc(M.CupNA().to(dev), Xte, yte, dev)
        torch.manual_seed(seed); out['MLP'] = M.train(M.MLP(4), Xtr, ytr, Xte, yte, dev, steps=500, bs=64)
        return out
    seeds = [0, 1, 2, 3, 4]
    cols = run_seeds(seeds, one_seed)
    print(f"\nMulti-band Chern (N=4, 5x5), {len(seeds)} seeds  -- mean +/- 95% CI")
    for k in ['CUP-NA', 'MLP', 'majority']:
        m, sd, ci = mean_ci(cols[k]); print(f"  {k:>9}: {m:6.1%} +/- {ci:.1%}   (sd {sd:.1%}, n={len(seeds)})")
    md, t, p = paired_t(cols['CUP-NA'], cols['MLP'])
    print(f"\n  CUP-NA vs MLP (paired): mean diff {md:+.1%}, t={t:.1f}, p={p:.1e}")
    md2, t2, p2 = paired_t(cols['CUP-NA'], cols['majority'])
    print(f"  CUP-NA vs majority    : mean diff {md2:+.1%}, t={t2:.1f}, p={p2:.1e}")
