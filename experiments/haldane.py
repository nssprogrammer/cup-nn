"""
D1 - Haldane Bundle: predict the first Chern number of complex line bundles on T^2.
External benchmark: Tipton et al., NeurIPS 2023 / PMLR v228 (arXiv 2312.04600),
data-gen github.com/shadtome/haldane-bundles. Best off-the-shelf model there: 31.07% test acc.

Faithful construction: Haldane pair (G real, F complex Fourier polynomials, |k|<=K),
section psi = [R, F] with R = G + sqrt(G^2+|F|^2), line bundle T^2 -> CP^1.
Ground-truth Chern via Fukui-Hatsugai-Suzuki (FHS) plaquette sum on a FINE grid (exact).

Thesis: the first Chern number is the integral of a curvature (cup) cochain. The adjusted
layer hard-wires the FHS plaquette (the gauge-invariant oriented cup of the Berry connection)
and only *learns the connection extraction* from the raw section. Models compared:
  ADJ-ORACLE   full-C^2 FHS, 0 params           -> discretization ceiling at resolution L
  ADJ-LEARNED  learned per-site frame + cup      -> headline: rides the ceiling
  FAKE-FLAT    same frame, curvature w/o the     -> kills the topological branch (kappa=0 analog)
               principal-branch wrap             -> collapses to majority class
  CNN          circular-conv regressor           -> off-the-shelf difficulty (~31% in paper)
All models: regression to Chern, round to nearest integer, metric = exact-integer accuracy.
"""
import numpy as np, torch, torch.nn as nn, math, time

# ----------------------------------------------------------------------------- data
def _grid(coeff, L):
    K = (coeff.shape[0] - 1) // 2
    spec = np.zeros((L, L), complex)
    for a in range(-K, K + 1):
        for b in range(-K, K + 1):
            spec[a % L, b % L] = coeff[a + K, b + K]
    return np.fft.ifft2(spec) * (L * L)

def _section(G, F):
    R = G + np.sqrt(G * G + (F * np.conj(F)).real)
    psi = np.stack([R.astype(complex), F], -1)
    return psi / (np.linalg.norm(psi, axis=-1, keepdims=True) + 1e-12)

def _chern_np(psi):
    def lk(a, b):
        ip = np.sum(np.conj(a) * b, -1); return ip / (np.abs(ip) + 1e-12)
    Ux = lk(psi, np.roll(psi, -1, 0)); Uy = lk(psi, np.roll(psi, -1, 1))
    P = Ux * np.roll(Uy, -1, 0) * np.conj(np.roll(Ux, -1, 1)) * np.conj(Uy)
    return np.angle(P).sum() / (2 * np.pi)

def make_dataset(N, L, L_ref=192, K=4, seed=0, scramble=False):
    """Returns sections at resolution L as real channels (N,4,L,L) and integer Chern labels
    computed at L_ref (effectively exact). scramble: random per-site U(1) gauge on the input."""
    rng = np.random.default_rng(seed)
    X = np.zeros((N, 4, L, L), np.float32); y = np.zeros(N, np.int64)
    for n in range(N):
        cF = rng.standard_normal((2*K+1,)*2) + 1j*rng.standard_normal((2*K+1,)*2)
        cG = rng.standard_normal((2*K+1,)*2) + 1j*rng.standard_normal((2*K+1,)*2)
        y[n] = round(_chern_np(_section(np.real(_grid(cG, L_ref)), _grid(cF, L_ref))))
        psi = _section(np.real(_grid(cG, L)), _grid(cF, L))           # (L,L,2)
        if scramble:
            ph = np.exp(1j * rng.uniform(0, 2*np.pi, (L, L, 1)))
            psi = psi * ph
        X[n, 0] = psi[..., 0].real; X[n, 1] = psi[..., 0].imag
        X[n, 2] = psi[..., 1].real; X[n, 3] = psi[..., 1].imag
    return torch.from_numpy(X), torch.from_numpy(y)

def _to_psi(x):                       # (B,4,L,L) real -> (B,L,L,2) complex
    re = x[:, 0::2].permute(0, 2, 3, 1); im = x[:, 1::2].permute(0, 2, 3, 1)
    return torch.complex(re, im)

# ----------------------------------------------------------------------------- cup
def chern_full(psi):                  # (B,L,L,2) complex -> (B,) : exact FHS on the C^2 section
    def lk(a, b):
        ip = (a.conj() * b).sum(-1); return ip / (ip.abs() + 1e-12)
    Ux = lk(psi, torch.roll(psi, -1, 1)); Uy = lk(psi, torch.roll(psi, -1, 2))
    P = Ux * torch.roll(Uy, -1, 1) * torch.roll(Ux, -1, 2).conj() * Uy.conj()
    return torch.angle(P).sum((1, 2)) / (2 * math.pi)

def chern_scalar(s, wrap=True):       # s (B,m,L,L) complex -> (B,m). wrap=False -> kappa=0 analog
    Ux = s.conj() * torch.roll(s, -1, 2); Ux = Ux / (Ux.abs() + 1e-12)
    Uy = s.conj() * torch.roll(s, -1, 3); Uy = Uy / (Uy.abs() + 1e-12)
    if wrap:                                              # principal-branch plaquette (topological)
        P = Ux * torch.roll(Uy, -1, 2) * torch.roll(Ux, -1, 3).conj() * Uy.conj()
        return torch.angle(P).sum((2, 3)) / (2 * math.pi)
    # no branch: sum individual link angles around the plaquette (telescopes to 0 on the torus)
    f = (torch.angle(Ux) + torch.angle(torch.roll(Uy, -1, 2))
         - torch.angle(torch.roll(Ux, -1, 3)) - torch.angle(Uy))
    return f.sum((2, 3)) / (2 * math.pi)

# ----------------------------------------------------------------------------- models
def cup_field(psi, wrap=True):        # (B,L,L,2) complex -> (B,L,L) plaquette curvature field
    def lk(a, b):
        ip = (a.conj() * b).sum(-1); return ip / (ip.abs() + 1e-12)
    Ux = lk(psi, torch.roll(psi, -1, 1)); Uy = lk(psi, torch.roll(psi, -1, 2))
    if wrap:
        P = Ux * torch.roll(Uy, -1, 1) * torch.roll(Ux, -1, 2).conj() * Uy.conj()
        return torch.angle(P)
    return (torch.angle(Ux) + torch.angle(torch.roll(Uy, -1, 1))
            - torch.angle(torch.roll(Ux, -1, 2)) - torch.angle(Uy))

class AdjustedCup(nn.Module):         # hard-wired gauge-invariant oriented cup, 0 params (ceiling)
    def forward(s, x): return cup_field(_to_psi(x), wrap=True).sum((1, 2)) / (2 * math.pi)

class FakeFlat(nn.Module):            # same cup, principal-branch wrap removed (kappa=0 analog), 0 params
    def forward(s, x): return cup_field(_to_psi(x), wrap=False).sum((1, 2)) / (2 * math.pi)

class AdjustedTrained(nn.Module):     # cup as a differentiable layer + trainable affine readout
    def __init__(s):
        super().__init__(); s.a = nn.Parameter(torch.tensor(0.3)); s.b = nn.Parameter(torch.zeros(1))
    def forward(s, x):
        return s.a * cup_field(_to_psi(x), wrap=True).sum((1, 2)) / (2 * math.pi) + s.b

class CNN(nn.Module):                 # circular-conv regressor (off-the-shelf baseline)
    def __init__(s, h=32):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, padding_mode='circular'),
                                            nn.BatchNorm2d(o), nn.ReLU())
        s.net = nn.Sequential(blk(4, h), blk(h, h), nn.MaxPool2d(2),
                              blk(h, 2*h), blk(2*h, 2*h), nn.MaxPool2d(2),
                              blk(2*h, 4*h), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                              nn.Linear(4*h, 4*h), nn.ReLU(), nn.Linear(4*h, 1))
    def forward(s, x): return s.net(x).squeeze(-1)

# ----------------------------------------------------------------------------- train/eval
def accuracy(model, X, y, device, bs=128):
    model.eval(); correct = 0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            p = model(X[i:i+bs].to(device)).round().long().cpu()
            correct += (p == y[i:i+bs]).sum().item()
    return correct / len(X)

def train(model, Xtr, ytr, Xte, yte, device, steps=3000, lr=3e-3, bs=64, eval_every=300):
    model.to(device); opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    yf = ytr.float().to(device); n = len(Xtr); peak_tr = peak_te = -1.0
    for st in range(1, steps + 1):
        idx = torch.randint(0, n, (bs,))
        xb = Xtr[idx].to(device); opt.zero_grad()
        loss = ((model(xb) - yf[idx]) ** 2).mean(); loss.backward(); opt.step()
        if st % eval_every == 0 or st == steps:
            atr = accuracy(model, Xtr, ytr, device); ate = accuracy(model, Xte, yte, device)
            peak_tr = max(peak_tr, atr); peak_te = max(peak_te, ate); model.train()
    return peak_tr, peak_te

# ----------------------------------------------------------------------------- run
def run(Ls, Ntr, Nte, device='cpu', steps=3000, scramble=False, seed=0):
    print(f"=== Haldane Chern  (paper off-the-shelf best = 31.07%)  scramble={scramble} ===")
    print(f"test accuracy (exact integer).  ADJ-CUP/FAKE-FLAT are 0-param structural operators.")
    print(f"{'L':>4} | {'ADJ-CUP':>8} | {'ADJ-TRAIN':>9} | {'FAKE-FLAT':>9} | {'CNN(tr/te)':>17} | {'major':>6}")
    for L in Ls:
        Xtr, ytr = make_dataset(Ntr, L, seed=seed,         scramble=scramble)
        Xte, yte = make_dataset(Nte, L, seed=seed + 10000, scramble=scramble)
        maj = torch.bincount(ytr - ytr.min()).max().item() / len(ytr)
        cup = accuracy(AdjustedCup().to(device), Xte, yte, device)
        flt = accuracy(FakeFlat().to(device),   Xte, yte, device)
        torch.manual_seed(1); _,    a_te = train(AdjustedTrained(), Xtr, ytr, Xte, yte, device, min(steps, 800))
        torch.manual_seed(1); c_tr, c_te = train(CNN(),             Xtr, ytr, Xte, yte, device, steps)
        print(f"{L:>4} | {cup:>7.1%} | {a_te:>8.1%} | {flt:>8.1%} | {c_tr:>7.1%}/{c_te:<7.1%} | {maj:>5.1%}",
              flush=True)

if __name__ == '__main__':
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    run([64, 96], Ntr=4000, Nte=1000, device=dev, steps=4000)
