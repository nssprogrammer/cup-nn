"""
Phase-C: 4D topological charge of compact U(1) lattice gauge theory.
Q = (1/32 pi^2) sum_x eps_{mu nu rho sigma} Fbar_{mu nu} Fbar_{rho sigma}
  = (1/4 pi^2)  sum_x ( F01 F23 - F02 F13 + F03 F12 )
with Fbar = wrapped plaquette angle (the field-theoretic charge; gauge invariant).

This is the cup F^F of the curvature 2-cochain with itself (deg 2 cup 2 -> 4) --
the 4D analogue of the 3D Chern-Simons / linking cups. Compare the adjusted
4D-cup head against a genuine 4D CNN (the lattice-ML baseline for Q regression).
"""
import numpy as np, torch, torch.nn as nn
torch.set_default_dtype(torch.float32)
# --------------------------------------------------------------------------- #
#  Lattice: plaquettes, topological charge, gauge transform                   #
# --------------------------------------------------------------------------- #
PI = math = float(np.pi)
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]   # plaquette orientations
def wrap(x): return (x + np.pi) % (2 * np.pi) - np.pi


def plaquettes(theta):
    """theta:(M,L,L,L,L,4) -> wrapped Fbar for the 6 orientations, each (M,L,L,L,L)."""
    F = {}
    for (mu, nu) in PAIRS:
        P = (theta[..., mu]
             + torch.roll(theta[..., nu], -1, dims=1 + mu)
             - torch.roll(theta[..., mu], -1, dims=1 + nu)
             - theta[..., nu])
        F[(mu, nu)] = wrap(P)
    return F

def topo_charge(theta):
    F = plaquettes(theta)
    dens = F[(0,1)] * F[(2,3)] - F[(0,2)] * F[(1,3)] + F[(0,3)] * F[(1,2)]
    return dens.sum(dim=(1, 2, 3, 4)) / (4 * np.pi ** 2)

def gauge_transform(theta, alpha):                 # alpha:(M,L,L,L,L)
    out = theta.clone()
    for mu in range(4):
        out[..., mu] = theta[..., mu] + (torch.roll(alpha, -1, dims=1 + mu) - alpha)
    return out


# --------------------------------------------------------------------------- #
#  Configuration generators (hot + GPU heatbath)                               #
# --------------------------------------------------------------------------- #
def hot_configs(M, L, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(M, L, L, L, L, 4, generator=g) * 2 * np.pi - np.pi).to(device)

def heatbath_u1(M, L, beta=1.0, sweeps=20, seed=0, device="cpu"):
    """Metropolis heatbath for compact U(1), Wilson action S=beta sum(1-cos P).
    Vectorised checkerboard updates. Returns (M,L,L,L,L,4) thermalised configs."""
    g = torch.Generator(device=device).manual_seed(seed)
    th = (torch.rand(M, L, L, L, L, 4, generator=g, device=device) * 2 * np.pi - np.pi)
    idx = torch.arange(L, device=device)
    grids = torch.meshgrid(idx, idx, idx, idx, indexing='ij')
    parity = sum(grids).remainder(2)                # (L,L,L,L) checkerboard
    for _ in range(sweeps):
        for mu in range(4):
            # staple sum for link (x,mu): sum over nu!=mu of two staples -> A e^{i phi}
            re = torch.zeros(M, L, L, L, L, device=device)
            im = torch.zeros(M, L, L, L, L, device=device)
            for nu in range(4):
                if nu == mu: continue
                tn = th[..., nu]; tm = th[..., mu]
                # forward staple: th_nu(x+mu) - th_mu(x+nu) - th_nu(x)
                s1 = torch.roll(tn, -1, dims=1+mu) - torch.roll(tm, -1, dims=1+nu) - tn
                # backward staple: -th_nu(x+mu-nu) - th_mu(x-nu) + th_nu(x-nu)
                s2 = (-torch.roll(torch.roll(tn, -1, dims=1+mu), 1, dims=1+nu)
                      - torch.roll(tm, 1, dims=1+nu) + torch.roll(tn, 1, dims=1+nu))
                re += torch.cos(s1) + torch.cos(s2)
                im += torch.sin(s1) + torch.sin(s2)
            A = torch.sqrt(re**2 + im**2) + 1e-12
            phi = torch.atan2(im, re)
            for col in (0, 1):                       # checkerboard: update one colour at a time
                mask = (parity == col).to(th.dtype)
                prop = (torch.rand(M, L, L, L, L, device=device, generator=g) * 2*np.pi - np.pi)
                cur = th[..., mu]
                # S_link = -beta A cos(theta + phi); Metropolis accept
                dS = -beta * A * (torch.cos(prop + phi) - torch.cos(cur + phi))
                acc = (torch.rand(M, L, L, L, L, device=device, generator=g) < torch.exp(-dS)).to(th.dtype)
                upd = mask * acc
                th[..., mu] = cur * (1 - upd) + prop * upd
    return th


# --------------------------------------------------------------------------- #
#  Models                                                                     #
# --------------------------------------------------------------------------- #
def mlp(sizes, act=nn.Tanh):
    L = []
    for a, b in zip(sizes[:-1], sizes[1:]): L += [nn.Linear(a, b), act()]
    return nn.Sequential(*L[:-1])

def plaq_angles(theta):                    # raw (unwrapped) plaquette angles (M,L,L,L,L,6)
    Ps = []
    for (mu, nu) in PAIRS:
        P = (theta[..., mu] + torch.roll(theta[..., nu], -1, dims=1+mu)
             - torch.roll(theta[..., mu], -1, dims=1+nu) - theta[..., nu])
        Ps.append(P)
    return torch.stack(Ps, -1)

class Adjusted4DCup(nn.Module):            # eps F^F cup of a learned curvature 2-cochain
    def __init__(s, h=32):
        super().__init__(); s.f = mlp([2, h, 1]); s.b = nn.Parameter(torch.zeros(1))
    def forward(s, theta):
        P = plaq_angles(theta)             # (M,...,6)
        Fh = s.f(torch.stack([P.cos(), P.sin()], -1)).squeeze(-1)   # learned Fbar (M,...,6)
        dens = Fh[...,0]*Fh[...,5] - Fh[...,1]*Fh[...,4] + Fh[...,2]*Fh[...,3]
        return dens.sum(dim=(1,2,3,4)) / (4*np.pi**2) + s.b

class FakeFlat4D(nn.Module):               # no cup: linear pool of learned curvature
    def __init__(s, h=32):
        super().__init__(); s.f = mlp([2, h, 1]); s.c = nn.Parameter(torch.zeros(6)); s.b = nn.Parameter(torch.zeros(1))
    def forward(s, theta):
        P = plaq_angles(theta)
        Fh = s.f(torch.stack([P.cos(), P.sin()], -1)).squeeze(-1)
        return (Fh * s.c).sum(dim=(1,2,3,4,5)) + s.b

class Conv4d(nn.Module):                    # circular 4D conv = sum of Conv3d over 4th-axis taps
    def __init__(s, cin, cout, k=3):
        super().__init__(); s.k = k
        s.convs = nn.ModuleList([nn.Conv3d(cin, cout, k, padding=k//2, padding_mode='circular')
                                 for _ in range(k)])
    def forward(s, x):                      # (B,C,a,b,c,d)
        B, C, a, b, c, d = x.shape; kh = s.k // 2; out = None
        for t in range(s.k):
            xs = torch.roll(x, -(t - kh), dims=5)
            xr = xs.permute(0, 5, 1, 2, 3, 4).reshape(B * d, C, a, b, c)
            o = s.convs[t](xr).reshape(B, d, -1, a, b, c).permute(0, 2, 3, 4, 5, 1)
            out = o if out is None else out + o
        return out

class CNN4d(nn.Module):                     # the lattice-ML baseline: 4D CNN on the link field
    def __init__(s, cin=8, h=16, layers=2):
        super().__init__(); ch = [cin] + [h]*layers
        s.convs = nn.ModuleList([Conv4d(ch[i], ch[i+1], 3) for i in range(layers)])
        s.head = mlp([h, h, 1], act=nn.ReLU)
    def forward(s, theta):
        f = torch.cat([theta.cos(), theta.sin()], -1).permute(0, 5, 1, 2, 3, 4)   # (M,8,L,L,L,L)
        for c in s.convs: f = torch.relu(c(f))
        return s.head(f.mean(dim=(2, 3, 4, 5))).squeeze(-1)


def r2(p, y, v): return 1.0 - ((p - y) ** 2).mean().item() / v
def fit(m, xtr, ytr, xte, yte, steps, lr, wd, mb=32, device="cpu"):
    m = m.to(device); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    vtr = ytr.var(unbiased=False).item(); vte = yte.var(unbiased=False).item()
    n = xtr.shape[0]; bt = -9; peak_tr = -9
    vtr1 = ytr[:1024].var(unbiased=False).item()
    for s in range(steps):
        idx = torch.randint(0, n, (min(mb, n),), device=device)
        opt.zero_grad(); ((m(xtr[idx]) - ytr[idx]) ** 2).mean().backward(); opt.step()
        if s % 50 == 0:
            with torch.no_grad():
                peak_tr = max(peak_tr, r2(m(xtr[:1024]), ytr[:1024], vtr1))   # PEAK train (memorization probe)
                bt = max(bt, r2(m(xte), yte, vte))                            # PEAK test
    return peak_tr, bt
def npar(m): return sum(p.numel() for p in m.parameters())

def run(L, M_list, steps=3000, beta=1.0, sweeps=20, device="cpu", use_heatbath=True, seed=0):
    gen = (lambda M, sd: heatbath_u1(M, L, beta=beta, sweeps=sweeps, seed=sd, device=device)) if use_heatbath \
          else (lambda M, sd: hot_configs(M, L, seed=sd, device=device))
    print(f"=== 4D topological charge  L={L}  {'heatbath b='+str(beta) if use_heatbath else 'hot'}  device={device} ===")
    print(f"{'M':>6} | {'ADJUSTED':>11} | {'FAKE-FLAT':>11} | {'CNN-4D':>11}")
    ute = gen(512, seed + 2); yte = topo_charge(ute)
    upool = gen(max(M_list), seed); ypool = topo_charge(upool)
    mu, sd = ypool.mean(), ypool.std()
    for M in M_list:
        xtr, ytr = upool[:M], (ypool[:M] - mu) / sd; yte_s = (yte - mu) / sd
        out = {}
        for tag, mk, lr, wd in [('adj', Adjusted4DCup, 3e-3, 0.0),
                                ('flat', FakeFlat4D, 3e-3, 0.0),
                                ('cnn', CNN4d, 1e-3, 1e-4)]:
            torch.manual_seed(1); m = mk()
            tr, te = fit(m, xtr, ytr, ute, yte_s, steps=steps, lr=lr, wd=wd, device=device)
            out[tag] = (tr, te)
        f = lambda p: f"{p[0]:+.2f}/{p[1]:+.2f}"
        print(f"{M:>6} | {f(out['adj']):>11} | {f(out['flat']):>11} | {f(out['cnn']):>11}", flush=True)


if __name__ == "__main__":
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # 4D topological charge (non-convolutional cup): only the adjusted layer generalizes
    run(L=6, M_list=[256, 1024, 4096], steps=3000, device=dev)
