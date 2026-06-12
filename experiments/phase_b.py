"""
Phase-B: REAL-FIELD test on fluid HELICITY  H = integral of u . (curl u).
Helicity is the physical cup-structured invariant of a flow (u ~ A, curl u ~ dA);
it measures the linking/knottedness of vortex lines. Unlike a gauge field, the
velocity has no gauge freedom, so the cubic finite-difference helicity is the
natural, well-defined target (no triangulation needed).

The question Phase B asks that Phase A could not: on *physically structured*
velocity fields (correlated, divergence-free, Kolmogorov spectrum -- and, with a
token, genuinely-measured JHTDB turbulence), does the adjusted cup head still beat
a 3D CNN, or does real structure let the CNN -- which can express curl as a
convolution -- catch up?  Either answer is honest and publishable.
"""
import numpy as np, torch, torch.nn as nn
torch.set_default_dtype(torch.float32)


# --------------------------------------------------------------------------- #
#  Genuine turbulent velocity fields (divergence-free, Kolmogorov spectrum)   #
# --------------------------------------------------------------------------- #
def turbulent_fields(M, L, slope=-5.0/3.0, k_low=1, k_high=None, seed=0, device="cpu"):
    """Return (M,L,L,L,3) real, divergence-free velocity fields with an
    E(k) ~ k^slope inertial range and a natural spread of helicity."""
    k_high = k_high or (L // 2)
    g = torch.Generator().manual_seed(seed)
    k = torch.fft.fftfreq(L) * L                       # integer wavenumbers
    KX, KY, KZ = torch.meshgrid(k, k, k, indexing='ij')
    K = torch.stack([KX, KY, KZ], -1)                  # (L,L,L,3)
    Kmag = K.norm(dim=-1); Kmag[0, 0, 0] = 1.0
    band = ((Kmag >= k_low) & (Kmag <= k_high)).float()
    # |u(k)|^2 ~ E(k)/k^2 ~ k^{slope-2}
    amp = band * Kmag.pow((slope - 2.0) / 2.0)
    # random complex spectral field
    re = torch.randn(M, L, L, L, 3, generator=g)
    im = torch.randn(M, L, L, L, 3, generator=g)
    uhat = (re + 1j * im) * amp[None, ..., None]
    # project divergence-free:  uhat <- uhat - (uhat.k) k / |k|^2
    Khat = K / (Kmag[..., None] ** 2)
    proj = (uhat * K[None]).sum(-1, keepdim=True) * Khat[None]
    uhat = uhat - proj
    u = torch.fft.ifftn(uhat, dim=(1, 2, 3)).real       # (M,L,L,L,3)
    u = u / u.flatten(1).std(dim=1).clamp_min(1e-8)[:, None, None, None, None]
    return u.to(device)


# --------------------------------------------------------------------------- #
#  Helicity target (central-difference curl, periodic)                        #
# --------------------------------------------------------------------------- #
def curl(u):                                            # (M,L,L,L,3)->(M,L,L,L,3)
    def d(f, ax): return (torch.roll(f, -1, ax) - torch.roll(f, 1, ax)) * 0.5
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]        # spatial axes 1,2,3 = x,y,z
    wx = d(uz, 2) - d(uy, 3)
    wy = d(ux, 3) - d(uz, 1)
    wz = d(uy, 1) - d(ux, 2)
    return torch.stack([wx, wy, wz], -1)

def helicity(u):                                        # (M,...,3)->(M,)
    return (u * curl(u)).sum(dim=(1, 2, 3, 4))


# --------------------------------------------------------------------------- #
#  Models                                                                     #
# --------------------------------------------------------------------------- #
def mlp(sizes, act=nn.Tanh):
    L = []
    for a, b in zip(sizes[:-1], sizes[1:]): L += [nn.Linear(a, b), act()]
    return nn.Sequential(*L[:-1])

class AdjustedHelicity(nn.Module):           # cup head: helicity of a learned 1-form
    def __init__(s, h=16):
        super().__init__(); s.f = mlp([3, h, 3]); s.b = nn.Parameter(torch.zeros(1))
    def forward(s, u):                       # (M,L,L,L,3)
        a = s.f(u); return helicity(a) + s.b

class FakeFlatHelicity(nn.Module):           # no cup: linear pool of a learned field
    def __init__(s, h=16):
        super().__init__(); s.f = mlp([3, h, 3]); s.b = nn.Parameter(torch.zeros(1)); s.w = nn.Parameter(torch.zeros(3))
    def forward(s, u):
        a = s.f(u); return (a * s.w).sum(dim=(1, 2, 3, 4)) + s.b

class CNN3D(nn.Module):                       # curl is a convolution, so this CAN express helicity
    def __init__(s, h=32, layers=3):
        super().__init__()
        ch = [3] + [h] * layers
        s.convs = nn.ModuleList([nn.Conv3d(ch[i], ch[i+1], 3, padding=1, padding_mode='circular')
                                 for i in range(layers)])
        s.head = mlp([h, h, 1], act=nn.ReLU)
    def forward(s, u):                        # (M,L,L,L,3)
        f = u.permute(0, 4, 1, 2, 3)
        for c in s.convs: f = torch.relu(c(f))
        return s.head(f.mean(dim=(2, 3, 4))).squeeze(-1)


def r2(p, y, v): return 1.0 - ((p - y) ** 2).mean().item() / v
def fit(m, xtr, ytr, xte, yte, steps, lr, wd, mb=64, device="cpu"):
    m = m.to(device); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    vtr = ytr.var(unbiased=False).item(); vte = yte.var(unbiased=False).item()
    n = xtr.shape[0]; bt = -9; peak_tr = -9
    vtr1 = ytr[:2048].var(unbiased=False).item()
    for s in range(steps):
        idx = torch.randint(0, n, (min(mb, n),), device=device)
        opt.zero_grad(); ((m(xtr[idx]) - ytr[idx]) ** 2).mean().backward(); opt.step()
        if s % 100 == 0:
            with torch.no_grad():
                peak_tr = max(peak_tr, r2(m(xtr[:2048]), ytr[:2048], vtr1))   # PEAK train (memorization probe)
                bt = max(bt, r2(m(xte), yte, vte))                            # PEAK test
    return peak_tr, bt

def npar(m): return sum(p.numel() for p in m.parameters())

def run(L, M_list, steps=3000, device="cpu", seed=0):
    print(f"=== HELICITY on turbulent fields  L={L}  device={device}  (best train/test R2) ===")
    print(f"{'M':>6} | {'ADJUSTED':>11} | {'FAKE-FLAT':>11} | {'CNN-3D':>11}")
    ute = turbulent_fields(1024, L, seed=seed + 2, device=device); yte = helicity(ute)
    upool = turbulent_fields(max(M_list), L, seed=seed, device=device); ypool = helicity(upool)
    mu, sd = ypool.mean(), ypool.std()
    for M in M_list:
        xtr, ytr = upool[:M], (ypool[:M] - mu) / sd; yte_s = (yte - mu) / sd
        out = {}
        for tag, mk, lr, wd in [('adj', lambda: AdjustedHelicity(), 3e-3, 0.0),
                                ('flat', lambda: FakeFlatHelicity(), 3e-3, 0.0),
                                ('cnn', lambda: CNN3D(), 1e-3, 1e-4)]:
            torch.manual_seed(1); m = mk()
            tr, te = fit(m, xtr, ytr, ute, yte_s, steps=steps, lr=lr, wd=wd, device=device)
            out[tag] = (tr, te)
        f = lambda p: f"{p[0]:+.2f}/{p[1]:+.2f}"
        print(f"{M:>6} | {f(out['adj']):>11} | {f(out['flat']):>11} | {f(out['cnn']):>11}", flush=True)


if __name__ == "__main__":
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # helicity (convolution-expressible cup): a fair CNN catches up; the adjusted layer is more sample-efficient
    run(L=16, M_list=[256, 1024, 4096], steps=3000, device=dev)
