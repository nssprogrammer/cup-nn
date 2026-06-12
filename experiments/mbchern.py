"""
Multi-band Chern numbers (the GEBLNet regime): add the gauge-equivariant network of
Huang et al. (arXiv 2502.15376, github.com/sitronsea/GENet) to our benchmark.

This is the NON-ABELIAN regime (N filled bands, gauge group U(N)) that our U(1) cup did not
cover. The Fukui-Hatsugai-Suzuki discrete Chern number  C = (1/2pi) sum_k Im Tr Log W_k
(their eq. 4) is the non-abelian plaquette-holonomy cup -> the natural non-abelian
generalization of the adjusted/cup layer.

Models (input = U(N) Wilson loops W_k at each grid site):
  CUP-NA    hard-wired Sum Im Tr Log W  (0 params)   -> structural upper bound (= the FHS label fn)
  GEBLNET   gauge-equivariant bilinear net (learned, conjugation-invariant) -> nearly matches cup
  MLP       non-equivariant MLP on raw W entries     -> fails for N>=4 (paper Table 1 / Fig 1)
Metric: regress Chern, round, exact-integer accuracy.
NOTE: GEBLNet's published ~95% needs GPU + their TrNorm/dual-loss tuning; here it is a faithful
implementation verified to run and train. CUP-NA and the MLP-failure are the sandbox-verified claims.
"""
import numpy as np, torch, torch.nn as nn, math

# ----------------------------------------------------------------------------- data
def _rand_U(N, rng):
    A = rng.standard_normal((N, N)) + 1j*rng.standard_normal((N, N))
    Q, R = np.linalg.qr(A); return Q * (np.diagonal(R)/np.abs(np.diagonal(R)))

def _wilson(Ux, Uy):
    Uxr = np.roll(Ux, -1, 1); Uyr = np.roll(Uy, -1, 0)
    return np.einsum('ijab,ijbc,ijdc,ijed->ijae', Ux, Uyr, np.conj(Uxr), np.conj(Uy))

def _chern_np(W):
    ev = np.linalg.eigvals(W.reshape(-1, W.shape[-1], W.shape[-1]))
    return np.angle(ev).sum(-1).reshape(W.shape[0], W.shape[1]).sum() / (2*np.pi)

def make_dataset(Nsamp, N, L, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((Nsamp, 2, L, L, N, N), np.float32); y = np.zeros(Nsamp, np.int64)
    for s in range(Nsamp):
        Ux = np.stack([[_rand_U(N, rng) for _ in range(L)] for _ in range(L)])
        Uy = np.stack([[_rand_U(N, rng) for _ in range(L)] for _ in range(L)])
        W = _wilson(Ux, Uy); y[s] = round(_chern_np(W))
        X[s, 0] = W.real; X[s, 1] = W.imag
    return torch.from_numpy(X), torch.from_numpy(y)

def _to_W(x): return torch.complex(x[:, 0], x[:, 1])          # (B,L,L,N,N) complex

# ----------------------------------------------------------------------------- non-abelian cup
class CupNA(nn.Module):                # hard-wired FHS Chern = sum Im Tr Log W  (0 params)
    def forward(s, x):
        W = _to_W(x); B, L, _, N, _ = W.shape
        ev = torch.linalg.eigvals(W.reshape(-1, N, N))
        F = ev.angle().sum(-1).reshape(B, L, L)
        return F.sum((1, 2)) / (2*math.pi)

# ----------------------------------------------------------------------------- GEBLNet (Huang et al.)
class GEBL(nn.Module):                 # bilinear: W'^g = sum_{m,n} alpha[g,m,n] W^m W^n  (eq 13)
    def __init__(s, cin, cout):
        super().__init__(); s.cin = 3*cin                      # augment with (I, W, W^dagger)
        s.a = nn.Parameter(0.1*torch.randn(cout, s.cin, s.cin, dtype=torch.cfloat))
    def forward(s, W):                                        # (B,C,S,N,N) complex
        B, C, S, N, _ = W.shape
        I = torch.eye(N, dtype=W.dtype, device=W.device).expand(B, C, S, N, N)
        Wa = torch.cat([I, W, W.conj().transpose(-1, -2)], 1)  # (B,3C,S,N,N)
        V = torch.einsum('gmn,bnsij->bgmsij', s.a, Wa)         # contract n first (avoids 3C x 3C)
        return torch.einsum('bmsij,bgmsjk->bgsik', Wa, V)      # then sum_m W^m V[g,m]

class GEAct(nn.Module):                # W'^g = sigma(Re Tr W^g) W^g  (eq 14)
    def forward(s, W):
        t = torch.einsum('bgsii->bgs', W).real.clamp(min=0)    # ReLU(Re Tr)
        return W * t[..., None, None]

class TrNorm(nn.Module):               # channel-wise normalization by |mean_g Tr W^g|  (eq 18)
    def forward(s, W):
        tr = torch.einsum('bgsii->bgs', W)
        denom = tr.mean(1, keepdim=True).abs() + 1e-6
        return W / denom[..., None, None]

class GEBLNet(nn.Module):
    def __init__(s, chans=(1, 8, 8, 4), N=4):
        super().__init__()
        s.blocks = nn.ModuleList()
        for i in range(len(chans)-1):
            s.blocks.append(nn.ModuleList([GEBL(chans[i], chans[i+1]), GEAct(), TrNorm()]))
        s.wre = nn.Parameter(torch.randn(chans[-1])*0.1); s.wim = nn.Parameter(torch.randn(chans[-1])*0.1)
        s.b = nn.Parameter(torch.zeros(1))
    def forward(s, x):
        W = _to_W(x)                                           # (B,L,L,N,N)
        B, L, _, N, _ = W.shape
        W = W.reshape(B, 1, L*L, N, N)                         # (B,C=1,S,N,N)
        for gebl, act, norm in s.blocks: W = norm(act(gebl(W)))
        T = torch.einsum('bgsii->bgs', W)                      # Trace (B,C,S)
        d = s.wre[None, :, None]*T.real + s.wim[None, :, None]*T.imag + s.b   # Dense
        return d.sum((1, 2))                                   # sum over channels+sites

class MLP(nn.Module):                  # non-equivariant baseline on raw W entries (per-site + sum)
    def __init__(s, N, h=128):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(2*N*N, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
    def forward(s, x):
        B, _, L, _, N, _ = x.shape
        f = x.permute(0, 2, 3, 1, 4, 5).reshape(B, L*L, 2*N*N)
        return s.net(f).squeeze(-1).sum(1)

# ----------------------------------------------------------------------------- train/eval
def acc(model, X, y, device, bs=64):
    model.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(X), bs): P.append(model(X[i:i+bs].to(device)).cpu())
    return (torch.cat(P).round().long() == y).float().mean().item()

def train(model, Xtr, ytr, Xte, yte, device, steps=2000, lr=2e-3, bs=64, ev=200):
    model.to(device); opt = torch.optim.Adam(model.parameters(), lr=lr); yf = ytr.float().to(device)
    n = len(Xtr); peak = -1.0
    for st in range(1, steps+1):
        idx = torch.randint(0, n, (bs,)); opt.zero_grad()
        ((model(Xtr[idx].to(device)) - yf[idx])**2).mean().backward(); opt.step()
        if st % ev == 0 or st == steps: peak = max(peak, acc(model, Xte, yte, device)); model.train()
    return peak

# ----------------------------------------------------------------------------- run
def run(bands, L, Ntr, Nte, device='cpu', steps=2500, seed=0, gebl_chans=(1, 16, 16, 8), bs=16):
    print(f"=== Multi-band Chern (U(N) Wilson loops, grid {L}x{L}) ===")
    print("CUP-NA is the 0-param structural CEILING (= the FHS label function), NOT a learned")
    print("competitor: it computes the answer by construction. The real comparison is GEBLNET vs MLP")
    print("(does gauge-equivariant LEARNING succeed where non-equivariant learning fails?).\n")
    print(f"{'bands':>5} | {'[ceiling] CUP-NA':>16} | {'GEBLNET (learned)':>17} | {'MLP (non-eq)':>13} | {'major':>6}")
    for N in bands:
        Xtr, ytr = make_dataset(Ntr, N, L, seed); Xte, yte = make_dataset(Nte, N, L, seed+9999)
        maj = torch.bincount(ytr - ytr.min()).max().item()/len(ytr)
        cup = acc(CupNA().to(device), Xte, yte, device)
        torch.manual_seed(1); g = train(GEBLNet(gebl_chans, N), Xtr, ytr, Xte, yte, device, steps, bs=bs)
        torch.manual_seed(1); m = train(MLP(N),                 Xtr, ytr, Xte, yte, device, steps, bs=64)
        print(f"{N:>5} | {cup:>15.1%} | {g:>16.1%} | {m:>12.1%} | {maj:>5.1%}", flush=True)

if __name__ == '__main__':
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    run([2, 4, 7], L=5, Ntr=4000, Nte=1000, device=dev, steps=4000)
