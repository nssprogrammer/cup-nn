"""
D4 - Linking number of 3D curves (knots/links), a different domain (geometry) for the cup bias.
Reuses the symmetric BF/mutual-helicity cup validated in the Phase-A linking experiment.

Pipeline (parallels D1):
  curves -> EXACT Gauss linking integral (independent integer ground truth)
         -> rasterize each curve to a divergence-free current field J on an L^3 grid (input)
  cup prediction = mutual helicity  H = Re sum_k conj(A1).J2,  A1 = i k x J1 / |k|^2
                   the inverse-curl 1/|k|^2 is the NON-LOCAL "adjustment" (analog of kappa)
Models:
  ADJ-CUP      mutual helicity (inv-curl) + 1 trainable scale   -> recovers Lk (discretization ceiling)
  FAKE-FLAT    same WITHOUT the inverse-curl (local/conv)       -> kills linking (analog of kappa=0)
  CNN          3D circular-conv regressor on the 6-channel J    -> linking is non-local; struggles
Metric: regression to Lk, round to nearest integer, exact-integer accuracy (+ R^2).
"""
import numpy as np, torch, torch.nn as nn, math

# ----------------------------------------------------------------------------- data
def _loop(rng, M=3, R=0.16, P=300, center=0.5):
    t = np.linspace(0, 1, P, endpoint=False); c = np.zeros((P, 3))
    for d in range(3):
        c[:, d] = R * np.cos(2*np.pi*t + rng.uniform(0, 2*np.pi)) * rng.uniform(0.6, 1.4)
        for m in range(2, M+1):
            c[:, d] += (R/m*rng.standard_normal())*np.cos(2*np.pi*m*t) \
                     + (R/m*rng.standard_normal())*np.sin(2*np.pi*m*t)
    return c + center

def gauss_link(c1, c2):
    dl1 = np.roll(c1, -1, 0) - c1; dl2 = np.roll(c2, -1, 0) - c2
    m1 = c1 + dl1/2; m2 = c2 + dl2/2
    diff = m1[:, None, :] - m2[None, :, :]; dist = np.linalg.norm(diff, axis=-1) + 1e-9
    num = np.sum(diff * np.cross(dl1[:, None, :], dl2[None, :, :]), -1)
    return np.sum(num / dist**3) / (4*np.pi)

def _rasterize(c, L):
    J = np.zeros((3, L, L, L)); dl = np.roll(c, -1, 0) - c; mid = (c + dl/2) % 1.0
    idx = np.floor(mid * L).astype(int) % L
    np.add.at(J, (slice(None), idx[:, 0], idx[:, 1], idx[:, 2]), dl.T)
    Jk = np.fft.fftn(J, axes=(1, 2, 3))
    kk = 2*np.pi*np.fft.fftfreq(L)*L
    K = np.stack(np.meshgrid(kk, kk, kk, indexing='ij')); k2 = (K**2).sum(0); k2[0, 0, 0] = 1
    Jk = Jk - K * (K * Jk).sum(0) / k2                       # Helmholtz projection -> div-free
    return np.real(np.fft.ifftn(Jk, axes=(1, 2, 3))).astype(np.float32)

def make_dataset(N, L, seed=0, tol=0.08):
    rng = np.random.default_rng(seed); X = np.zeros((N, 6, L, L, L), np.float32); y = np.zeros(N, np.int64)
    n = 0
    while n < N:
        c1 = _loop(rng); c2 = _loop(rng); g = gauss_link(c1, c2)
        if abs(g - round(g)) > tol:                          # drop near-degenerate (non-integer) configs
            continue
        X[n, 0:3] = _rasterize(c1, L); X[n, 3:6] = _rasterize(c2, L); y[n] = round(g); n += 1
    return torch.from_numpy(X), torch.from_numpy(y)

# ----------------------------------------------------------------------------- cup
def _kgrid(L, device):
    kk = 2*np.pi*np.fft.fftfreq(L)*L
    K = torch.tensor(np.stack(np.meshgrid(kk, kk, kk, indexing='ij')), dtype=torch.float32, device=device)
    k2 = (K**2).sum(0).clone(); k2[0, 0, 0] = 1.0
    return K, k2

def mutual_helicity(J, K, k2, inv_curl=True):                # J (B,6,L,L,L) real -> (B,)
    J1 = torch.fft.fftn(J[:, 0:3], dim=(2, 3, 4)); J2 = torch.fft.fftn(J[:, 3:6], dim=(2, 3, 4))
    cx = torch.stack([K[1]*J1[:, 2] - K[2]*J1[:, 1],
                      K[2]*J1[:, 0] - K[0]*J1[:, 2],
                      K[0]*J1[:, 1] - K[1]*J1[:, 0]], 1)      # K x J1
    A1 = 1j * cx / (k2 if inv_curl else 1.0)
    A1[:, :, 0, 0, 0] = 0
    return torch.real((A1.conj() * J2).sum((1, 2, 3, 4))) / (2*math.pi)

def _helicity_feats(X, K, k2, inv, device, bs=64):
    out = []
    for i in range(0, len(X), bs):
        out.append(mutual_helicity(X[i:i+bs].to(device), K, k2, inv).cpu())
    return torch.cat(out)

def cup_calibrated(Xtr, ytr, Xte, yte, inv, device):
    """0-param structural cup + closed-form (a,b) least-squares calibration on train (no SGD).
    This is the honest 'structural operator' evaluation, matching Haldane's ADJ-CUP."""
    L = Xtr.shape[-1]; K, k2 = _kgrid(L, device)
    htr = _helicity_feats(Xtr, K, k2, inv, device); hte = _helicity_feats(Xte, K, k2, inv, device)
    a = (htr * ytr.float()).sum() / (htr * htr).sum().clamp_min(1e-12)
    b = (ytr.float() - a * htr).mean()
    p = a * hte + b
    acc = (p.round().long() == yte).float().mean().item()
    r2 = 1 - ((p - yte.float())**2).mean().item() / (yte.float().var(unbiased=False).item() + 1e-9)
    return acc, r2

class CNN(nn.Module):                # 3D circular-conv regressor on the 6-channel current field
    def __init__(s, h=16):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv3d(i, o, 3, padding=1, padding_mode='circular'),
                                            nn.BatchNorm3d(o), nn.ReLU())
        s.net = nn.Sequential(blk(6, h), blk(h, h), nn.MaxPool3d(2), blk(h, 2*h), blk(2*h, 2*h),
                              nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(2*h, 2*h), nn.ReLU(),
                              nn.Linear(2*h, 1))
    def forward(s, x): return s.net(x).squeeze(-1)

# ----------------------------------------------------------------------------- train/eval
def acc_r2(model, X, y, device, bs=64):
    model.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(X), bs): P.append(model(X[i:i+bs].to(device)).cpu())
    p = torch.cat(P); yi = y.float()
    a = (p.round().long() == y).float().mean().item()
    r2 = 1 - ((p - yi)**2).mean().item() / (yi.var(unbiased=False).item() + 1e-9)
    return a, r2

def train(model, Xtr, ytr, Xte, yte, device, steps=2000, lr=3e-3, bs=32, ev=200):
    model.to(device); opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    yf = ytr.float().to(device); n = len(Xtr); peak = (-9, -9)
    for st in range(1, steps+1):
        idx = torch.randint(0, n, (bs,)); opt.zero_grad()
        (((model(Xtr[idx].to(device)) - yf[idx])**2).mean()).backward(); opt.step()
        if st % ev == 0 or st == steps:
            a, r = acc_r2(model, Xte, yte, device); peak = max(peak, (a, r)); model.train()
    return peak

# ----------------------------------------------------------------------------- run
def run(Ls, Ntr, Nte, device='cpu', steps=2500, seed=0):
    print("=== D4 linking number of 3D curves (ground truth = Gauss integral) ===")
    print("ADJ-CUP / FAKE-FLAT are 0-param structural operators (closed-form scale calibration on train).")
    print(f"{'L':>4} | {'ADJ-CUP(acc/R2)':>17} | {'FAKE-FLAT':>15} | {'CNN':>15} | {'major':>6}")
    for L in Ls:
        Xtr, ytr = make_dataset(Ntr, L, seed=seed); Xte, yte = make_dataset(Nte, L, seed=seed+9999)
        maj = torch.bincount(ytr - ytr.min()).max().item() / len(ytr)
        a_cup = cup_calibrated(Xtr, ytr, Xte, yte, True,  device)   # inv-curl (the cup)
        a_flt = cup_calibrated(Xtr, ytr, Xte, yte, False, device)   # no inv-curl (kappa=0 analog)
        torch.manual_seed(1); a_cnn = train(CNN(), Xtr, ytr, Xte, yte, device, steps)
        print(f"{L:>4} | {a_cup[0]:>7.1%}/{a_cup[1]:<+7.2f} | {a_flt[0]:>6.1%}/{a_flt[1]:<+6.2f} | "
              f"{a_cnn[0]:>6.1%}/{a_cnn[1]:<+6.2f} | {maj:>5.1%}", flush=True)

if __name__ == '__main__':
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    run([32, 48], Ntr=3000, Nte=1000, device=dev, steps=3000)
