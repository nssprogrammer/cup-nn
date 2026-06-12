"""
Phase-A: scale + the CNN's true ceiling for the adjusted cup-product layer vs
a periodic 3D CNN, on gauge-invariant Chern-Simons and linking observables,
over a Kuhn-triangulated 3-torus at arbitrary L.

Everything that touches the complex is SPARSE (dense boundary maps are
impossible at L>=8). The gauge-invariance gate uses only sparse mat-vecs and
an explicitly-constructed fundamental 3-cycle, so it scales to L=16+.

Usage:
    python phase_a.py --L 8 --gate-only
    python phase_a.py --L 8 --target cs   --M 64 256 1024 4096 16384 --device cuda
    python phase_a.py --L 8 --target link --M 64 256 1024 4096 16384 --device cuda

Honest notes:
  * config generator here is i.i.d. Gaussian link angles (reproducible, gives
    good CS/link spread). Swap in a real U(1) heatbath at `make_configs` for
    genuine Monte-Carlo ensembles -- the gauge-invariant targets are defined
    for ANY config, so nothing downstream changes.
  * the adjusted head's cup == the target's cup (matched bias). That is the
    thesis (this bias is FOR cup-structured observables), stated openly.
"""
import argparse, time, math
import numpy as np
import torch
import torch.nn as nn

# --------------------------------------------------------------------------- #
#  Kuhn-triangulated 3-torus, sparse, L-scalable                              #
# --------------------------------------------------------------------------- #
def _inversions(seq):
    p = 0
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                p += 1
    return p


def build_torus_sparse(L, device="cpu", dtype=torch.float64):
    """Return a dict of sparse operators + index tensors + the 3-cycle w."""
    perms = [(0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)]
    perm_sign = {p: (1 if _inversions(p) % 2 == 0 else -1) for p in perms}
    e = [np.array([1,0,0]), np.array([0,1,0]), np.array([0,0,1])]

    def lin(p):
        return (int(p[0]) % L) * L * L + (int(p[1]) % L) * L + (int(p[2]) % L)

    # tets with orientation coefficient w_t making sum a cycle
    tet_w = {}                       # sorted-tuple -> +-1
    for x0 in range(L):
        for x1 in range(L):
            for x2 in range(L):
                x = np.array([x0, x1, x2])
                for s in perms:
                    a, b, c = s
                    P = [x, x+e[a], x+e[a]+e[b], x+e[a]+e[b]+e[c]]
                    lins = [lin(p) for p in P]
                    if len(set(lins)) != 4:
                        continue
                    par = 1 if _inversions(lins) % 2 == 0 else -1
                    w_t = perm_sign[s] * par           # see derivation in notes
                    tet_w[tuple(sorted(lins))] = w_t
    tets = sorted(tet_w.keys())

    # collect faces, edges
    from itertools import combinations
    tri_set, edge_set, vert_set = set(), set(), set()
    for t in tets:
        for f in combinations(t, 3): tri_set.add(f)
        vert_set.update(t)
    for f in tri_set:
        for ed in combinations(f, 2): edge_set.add(ed)
    V = sorted(vert_set); E = sorted(edge_set); F = sorted(tri_set); T = tets
    vi = {v:i for i,v in enumerate(V)}; ei = {x:i for i,x in enumerate(E)}
    fi = {x:i for i,x in enumerate(F)}
    nV,nE,nF,nT = len(V),len(E),len(F),len(T)

    def sp(rows, cols, vals, shape):
        idx = torch.tensor([rows, cols], dtype=torch.long)
        return torch.sparse_coo_tensor(idx, torch.tensor(vals, dtype=dtype),
                                       shape, device=device).coalesce()

    # B1 (V,E)
    r,c,v = [],[],[]
    for x,(i,j) in enumerate(E):
        r += [vi[j], vi[i]]; c += [x, x]; v += [1.0, -1.0]
    B1 = sp(r,c,v,(nV,nE))
    # coboundary d1 = B2^T (F,E):  dA = cob1 @ A
    r,c,v = [],[],[]
    for x,(i,j,k) in enumerate(F):
        r += [x,x,x]; c += [ei[(j,k)], ei[(i,k)], ei[(i,j)]]; v += [1.0,-1.0,1.0]
    cob1 = sp(r,c,v,(nF,nE))
    # B3 (F,T)
    r,c,v = [],[],[]
    for x,(i,j,k,l) in enumerate(T):
        r += [fi[(j,k,l)], fi[(i,k,l)], fi[(i,j,l)], fi[(i,j,k)]]
        c += [x,x,x,x]; v += [1.0,-1.0,1.0,-1.0]
    B3 = sp(r,c,v,(nF,nT))

    w = torch.tensor([tet_w[t] for t in T], dtype=dtype, device=device)

    # cup index tensors (over tets)
    cs_front_face = torch.tensor([fi[(a,b,c)]   for (a,b,c,d) in T], device=device)
    cs_back_edge  = torch.tensor([ei[(c,d)]     for (a,b,c,d) in T], device=device)
    lk_front_edge = torch.tensor([ei[(a,b)]     for (a,b,c,d) in T], device=device)
    lk_back_face  = torch.tensor([fi[(b,c,d)]   for (a,b,c,d) in T], device=device)

    # edge <-> (L,L,L,7) grid (for the CNN)
    Disp = [(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1)]
    gidx = np.zeros((L,L,L,7), np.int64); gsign = np.zeros((L,L,L,7), np.float32)
    for x0 in range(L):
        for x1 in range(L):
            for x2 in range(L):
                for ti,d in enumerate(Disp):
                    p = lin((x0,x1,x2)); q = lin((x0+d[0],x1+d[1],x2+d[2]))
                    key = tuple(sorted((p,q)))
                    gidx[x0,x1,x2,ti] = ei[key]
                    gsign[x0,x1,x2,ti] = 1.0 if p < q else -1.0
    grid_idx = torch.tensor(gidx, device=device)
    grid_sign = torch.tensor(gsign, dtype=torch.float32, device=device)

    # directed 1-skeleton for a vanilla GNN (orientation via per-direction sign)
    dsrc, ddst, dedge, dsign = [], [], [], []
    for x, (i, j) in enumerate(E):
        a, b = vi[i], vi[j]
        dsrc += [a, b]; ddst += [b, a]; dedge += [x, x]; dsign += [1.0, -1.0]
    dir_src = torch.tensor(dsrc, device=device); dir_dst = torch.tensor(ddst, device=device)
    dir_edge = torch.tensor(dedge, device=device)
    dir_sign = torch.tensor(dsign, dtype=torch.float32, device=device)

    return dict(L=L, V=V, E=E, vi=vi, nV=nV, nE=nE, nF=nF, nT=nT,
                dir_src=dir_src, dir_dst=dir_dst, dir_edge=dir_edge, dir_sign=dir_sign,
                B1=B1, cob1=cob1, B3=B3, w=w,
                cs_front_face=cs_front_face, cs_back_edge=cs_back_edge,
                lk_front_edge=lk_front_edge, lk_back_face=lk_back_face,
                grid_idx=grid_idx, grid_sign=grid_sign, edges=E, device=device, dtype=dtype)


# --------------------------------------------------------------------------- #
#  Observables                                                                #
# --------------------------------------------------------------------------- #
def cast_complex(K, dtype):
    """Return a copy of the complex with sparse ops + w in `dtype` (for training).
    Build/gate in float64; train in float32."""
    K2 = dict(K)
    for k in ('B1', 'cob1', 'B3'):
        K2[k] = K[k].to(dtype).coalesce()
    K2['w'] = K['w'].to(dtype)
    K2['B1t'] = K2['B1'].t().coalesce()      # (E,V)
    K2['B2']  = K2['cob1'].t().coalesce()     # (E,F)  (cob1 = B2^T)
    K2['B3t'] = K2['B3'].t().coalesce()      # (T,F)
    # spectral scale for the Hodge 1-Laplacian L1 = B1^T B1 + B2 B2^T (power iteration)
    dev = K2['B1'].device
    v = torch.randn(K2['nE'], 1, dtype=dtype, device=dev)
    def _L1v(u):
        return (torch.sparse.mm(K2['B1t'], torch.sparse.mm(K2['B1'], u))
                + torch.sparse.mm(K2['B2'], torch.sparse.mm(K2['cob1'], u)))
    lam = 1.0
    for _ in range(25):
        w = _L1v(v); lam = (w.norm() / v.norm()).item(); v = w / (w.norm() + 1e-9)
    K2['L1_scale'] = 1.0 / max(lam, 1e-6)
    K2['dtype'] = dtype
    return K2


def dA(K, A):                                   # A:(M,E)->(M,F)
    return torch.sparse.mm(K['cob1'], A.t()).t()

def cs(K, A):                                   # Chern-Simons (M,E)->(M,)
    d = dA(K, A)
    return torch.einsum('t,mt->m', K['w'], d[:, K['cs_front_face']] * A[:, K['cs_back_edge']])

def link(K, A1, A2):                            # symmetric BF/linking (M,E)x(M,E)->(M,)
    d1 = dA(K, A1); d2 = dA(K, A2)
    fe, bf = K['lk_front_edge'], K['lk_back_face']
    t1 = torch.einsum('t,mt->m', K['w'], A1[:, fe] * d2[:, bf])
    t2 = torch.einsum('t,mt->m', K['w'], A2[:, fe] * d1[:, bf])
    return 0.5 * (t1 + t2)


# --------------------------------------------------------------------------- #
#  Gauge-invariance gate (sparse, scales to large L)                          #
# --------------------------------------------------------------------------- #
def gauge_transform(K, theta, alpha):           # theta:(M,E), alpha:(M,V)
    A = K['B1']                                 # (V,E);  (d alpha)_e = sum_v B1[v,e] alpha_v
    dalpha = torch.sparse.mm(A.t(), alpha.t()).t()   # (M,E)
    return theta + dalpha

def gate(K, n_probe=6, tol=1e-9, full_betti_if_small=True):
    dev, dt = K['device'], K['dtype']
    print(f"--- gauge-invariance gate: L={K['L']}  V,E,F,T = {K['nV']},{K['nE']},{K['nF']},{K['nT']} ---")
    ok = True
    # (0) chain complex: d.d = 0  via random probes (sparse mat-vec only)
    md1, md2 = 0.0, 0.0
    for _ in range(n_probe):
        cF = torch.randn(1, K['nF'], device=dev, dtype=dt)
        b2c = torch.sparse.mm(K['cob1'].t(), cF.t()).t()        # B2 @ c   (E,)
        d1 = torch.sparse.mm(K['B1'], b2c.t()).t()              # B1 B2 c
        md1 = max(md1, d1.abs().max().item())
        xT = torch.randn(1, K['nT'], device=dev, dtype=dt)
        b3 = torch.sparse.mm(K['B3'], xT.t()).t()               # B3 @ x   (F,)
        d2 = torch.sparse.mm(K['cob1'].t(), b3.t()).t()         # B2 B3 x
        md2 = max(md2, d2.abs().max().item())
    print(f"  (0) d1.d2 probe={md1:.1e}  d2.d3 probe={md2:.1e}  -> {'OK' if max(md1,md2)<tol else 'FAIL'}")
    ok &= max(md1, md2) < tol
    # (1) fundamental 3-cycle: d3 w = 0
    b3w = torch.sparse.mm(K['B3'], K['w'].unsqueeze(1)).squeeze(1)
    mw = b3w.abs().max().item()
    print(f"  (1) d3.w (3-cycle) = {mw:.1e}  -> {'OK' if mw<tol else 'FAIL'}")
    ok &= mw < tol
    # (2) CS gauge invariance
    M = 8
    A = torch.randn(M, K['nE'], device=dev, dtype=dt) * 0.8
    al = torch.randn(M, K['nV'], device=dev, dtype=dt) * 0.6
    dcs = (cs(K, A) - cs(K, gauge_transform(K, A, al))).abs().max().item()
    print(f"  (2) CS gauge inv = {dcs:.1e}  -> {'OK' if dcs<tol else 'FAIL'}")
    ok &= dcs < tol
    # (3) linking gauge invariance (both fields) + symmetry
    A2 = torch.randn(M, K['nE'], device=dev, dtype=dt) * 0.8
    al2 = torch.randn(M, K['nV'], device=dev, dtype=dt) * 0.6
    d_l1 = (link(K, A, A2) - link(K, gauge_transform(K, A, al), A2)).abs().max().item()
    d_l2 = (link(K, A, A2) - link(K, A, gauge_transform(K, A2, al2))).abs().max().item()
    sym  = (link(K, A, A2) - link(K, A2, A)).abs().max().item()
    print(f"  (3) link gauge inv a1={d_l1:.1e} a2={d_l2:.1e} symmetry={sym:.1e}  "
          f"-> {'OK' if max(d_l1,d_l2,sym)<tol else 'FAIL'}")
    ok &= max(d_l1, d_l2, sym) < tol
    # (optional) full Betti at small L only
    if full_betti_if_small and K['nE'] <= 1200:
        B1 = K['B1'].to_dense().cpu().numpy()
        B2 = K['cob1'].t().to_dense().cpu().numpy()
        B3 = K['B3'].to_dense().cpu().numpy()
        rk = lambda Mx: int(np.linalg.matrix_rank(Mx))
        r1,r2,r3 = rk(B1),rk(B2),rk(B3)
        betti = (K['nV']-r1, (K['nE']-r1)-r2, (K['nF']-r2)-r3, K['nT']-r3)
        print(f"  (+) full Betti = {betti}  (T^3 wants (1,3,3,1)) -> {'OK' if betti==(1,3,3,1) else 'FAIL'}")
        ok &= betti == (1,3,3,1)
    print(f"  GATE: {'PASS' if ok else 'FAIL'}\n")
    assert ok, "gauge-invariance gate FAILED -- do not train"
    return ok


# --------------------------------------------------------------------------- #
#  Data                                                                       #
# --------------------------------------------------------------------------- #
def make_configs(K, n, fields=1, scale=0.8, seed=0):
    """Return `fields` config tensors (n, nE) on CPU (float32). Minibatches are
    moved to GPU lazily during training to keep VRAM flat in M and L."""
    g = torch.Generator(device='cpu').manual_seed(seed)
    return [torch.randn(n, K['nE'], generator=g, dtype=torch.float32) * scale
            for _ in range(fields)]
    # --- genuine Monte-Carlo configs: replace the line above with a U(1)
    #     heatbath under a Wilson plaquette action. Targets are gauge-invariant
    #     for any config, so nothing downstream changes.


def featurize(K, cfgs, kind):
    """cfgs: tuple of (B, nE) tensors already on device. -> model input."""
    if kind == 'cs_edge':
        A, = cfgs; return torch.stack([A.cos(), A.sin()], -1)
    if kind == 'cs_grid':
        A, = cfgs; g = to_grid(K, A)
        return torch.stack([g.cos(), g.sin()], -1).reshape(*g.shape[:-1], 14)
    if kind == 'lk_edge':
        A1, A2 = cfgs; return torch.stack([A1.cos(), A1.sin(), A2.cos(), A2.sin()], -1)
    if kind == 'lk_grid':
        A1, A2 = cfgs; g1, g2 = to_grid(K, A1), to_grid(K, A2)
        return torch.cat([g1.cos(), g1.sin(), g2.cos(), g2.sin()], -1)
    if kind == 'cs_gnn':
        A, = cfgs; return A.unsqueeze(-1)          # (B,E,1) raw angles
    if kind == 'lk_gnn':
        A1, A2 = cfgs; return torch.stack([A1, A2], -1)   # (B,E,2) raw angles
    raise ValueError(kind)


def target_chunked(K, cfgs, fn, device, chunk=2048):
    """Compute a gauge-invariant target over a CPU config pool, in GPU chunks."""
    n = cfgs[0].shape[0]; outs = []
    for s0 in range(0, n, chunk):
        cb = tuple(c[s0:s0+chunk].to(device) for c in cfgs)
        outs.append(fn(K, *cb).detach().cpu())
    return torch.cat(outs)


def to_grid(K, A):                              # (M,E)->(M,L,L,L,7)
    return K['grid_sign'] * A[:, K['grid_idx']]


# --------------------------------------------------------------------------- #
#  Models                                                                     #
# --------------------------------------------------------------------------- #
def mlp(sizes, act=nn.Tanh):
    layers = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(a, b), act()]
    return nn.Sequential(*layers[:-1])

class AdjustedCS(nn.Module):
    def __init__(self, K, h=16):
        super().__init__(); self.K = K; self.f = mlp([2, h, 1]); self.b = nn.Parameter(torch.zeros(1))
    def forward(self, edge_feats):              # (M,E,2)
        a = self.f(edge_feats).squeeze(-1)      # (M,E)
        return cs(self.K, a) + self.b

class AdjustedLink(nn.Module):
    def __init__(self, K, h=16):
        super().__init__(); self.K = K; self.f = mlp([4, h, 2]); self.b = nn.Parameter(torch.zeros(1))
    def forward(self, edge_feats):              # (M,E,4)
        a = self.f(edge_feats)
        return link(self.K, a[..., 0], a[..., 1]) + self.b

class FakeFlat(nn.Module):
    def __init__(self, K, in_ch, n_field, h=16):
        super().__init__(); self.f = mlp([in_ch, h, n_field])
        self.c = nn.Parameter(torch.zeros(K['nE'] * n_field)); self.b = nn.Parameter(torch.zeros(1))
    def forward(self, edge_feats):
        a = self.f(edge_feats).reshape(edge_feats.shape[0], -1)
        return (a * self.c).sum(-1) + self.b

class CNN3D(nn.Module):
    def __init__(self, K, in_ch, h=32, layers=3):
        super().__init__(); self.L = K['L']
        ch = [in_ch] + [h] * layers
        self.convs = nn.ModuleList([nn.Conv3d(ch[i], ch[i+1], 3, padding=1,
                                    padding_mode='circular') for i in range(layers)])
        self.head = mlp([h, h, 1], act=nn.ReLU)
    def forward(self, grid_feats):              # (M,L,L,L,C)
        f = grid_feats.permute(0, 4, 1, 2, 3)
        for c in self.convs: f = torch.relu(c(f))
        return self.head(f.mean(dim=(2, 3, 4))).squeeze(-1)


class GNNVanilla(nn.Module):
    """Vanilla edge-featured MPNN on the 1-skeleton. Orientation-aware edge
    features (sin flips sign with edge direction); global sum-pool readout."""
    def __init__(self, K, n_field, h=64, layers=3):
        super().__init__(); self.K = K; self.nf = n_field; self.h = h; self.layers = layers
        self.init = nn.Parameter(torch.zeros(h))
        self.msg = nn.ModuleList([mlp([h + 2 * n_field, h, h], act=nn.ReLU) for _ in range(layers)])
        self.upd = nn.ModuleList([mlp([2 * h, h], act=nn.ReLU) for _ in range(layers)])
        self.head = mlp([h, h, 1], act=nn.ReLU)
    def forward(self, raw):                       # raw:(B,E,nf) raw angles
        K = self.K; B = raw.shape[0]; V = K['nV']
        de, sg, src, dst = K['dir_edge'], K['dir_sign'], K['dir_src'], K['dir_dst']
        ang = raw[:, de, :]                        # (B,2E,nf)
        eattr = torch.cat([ang.cos(), ang.sin() * sg.view(1, -1, 1)], -1)   # (B,2E,2nf)
        hv = self.init.view(1, 1, -1).expand(B, V, self.h).contiguous()
        for l in range(self.layers):
            m = self.msg[l](torch.cat([hv[:, src, :], eattr], -1))          # (B,2E,h)
            agg = torch.zeros(B, V, self.h, device=raw.device, dtype=raw.dtype)
            agg.index_add_(1, dst, m)
            hv = hv + self.upd[l](torch.cat([hv, agg], -1))
        return self.head(hv.sum(1)).squeeze(-1)


def spmm_feat(B, X):                               # B:(a,b) sparse, X:(M,b,d) -> (M,a,d)
    M, b, d = X.shape
    Y = torch.sparse.mm(B, X.permute(1, 0, 2).reshape(b, M * d))
    return Y.reshape(Y.shape[0], M, d).permute(1, 0, 2).contiguous()


class SimplicialMPNN(nn.Module):
    """Strong structured baseline: oriented message passing across ALL cell
    levels (V,E,F,T) via the signed boundary maps, with a fundamental-cycle-
    weighted tet readout. Sees the 2-/3-cells the cup lives on; the only thing
    it lacks vs the adjusted head is the hard-wired cup itself."""
    def __init__(self, K, in_ch, h=32, layers=3):
        super().__init__(); self.K = K; self.h = h; self.layers = layers
        self.enc = mlp([in_ch, h, h])                 # edge encoder from gauge feats
        self.u0 = nn.ModuleList([mlp([2 * h, h], act=nn.ReLU) for _ in range(layers)])  # self+down
        self.u1 = nn.ModuleList([mlp([3 * h, h], act=nn.ReLU) for _ in range(layers)])  # self+up+down
        self.u2 = nn.ModuleList([mlp([3 * h, h], act=nn.ReLU) for _ in range(layers)])
        self.u3 = nn.ModuleList([mlp([2 * h, h], act=nn.ReLU) for _ in range(layers)])  # self+up
        self.head = mlp([4 * h, h, 1], act=nn.ReLU)
    def forward(self, edge_feats):                    # (M,E,in_ch)
        K = self.K; M = edge_feats.shape[0]; dev = edge_feats.device; H = self.h
        h1 = self.enc(edge_feats)
        h0 = torch.zeros(M, K['nV'], H, device=dev)
        h2 = torch.zeros(M, K['nF'], H, device=dev)
        h3 = torch.zeros(M, K['nT'], H, device=dev)
        for l in range(self.layers):
            dn0 = spmm_feat(K['B1'],  h1)             # V <- E
            up1 = spmm_feat(K['B1t'], h0)             # E <- V
            dn1 = spmm_feat(K['B2'],  h2)             # E <- F
            up2 = spmm_feat(K['cob1'], h1)            # F <- E   (cob1 = B2^T)
            dn2 = spmm_feat(K['B3'],  h3)             # F <- T
            up3 = spmm_feat(K['B3t'], h2)             # T <- F
            h0 = h0 + self.u0[l](torch.cat([h0, dn0], -1))
            h1n = h1 + self.u1[l](torch.cat([h1, up1, dn1], -1))
            h2n = h2 + self.u2[l](torch.cat([h2, up2, dn2], -1))
            h3n = h3 + self.u3[l](torch.cat([h3, up3], -1))
            h1, h2, h3 = h1n, h2n, h3n
        w = K['w'].view(1, -1, 1)
        r = torch.cat([(w * h3).sum(1), h3.sum(1), h2.sum(1), h1.sum(1)], -1)
        return self.head(r).squeeze(-1)


def apply_L1(K, x):                         # scaled Hodge 1-Laplacian on edge features (M,E,d)
    down = spmm_feat(K['B1t'], spmm_feat(K['B1'], x))     # B1^T B1 x  (shared-vertex)
    up   = spmm_feat(K['B2'],  spmm_feat(K['cob1'], x))   # B2 B2^T x  (shared-triangle)
    return (down + up) * K['L1_scale']

class SimpConv(nn.Module):                  # filter = sum_{i=0}^N W_i L1^i  (Ebli et al.)
    def __init__(s, K, cin, cout, N=5):
        super().__init__(); s.K = K; s.N = N
        s.W = nn.Parameter(torch.randn(N + 1, cin, cout) / (cin ** 0.5 * (N + 1)))
    def forward(s, x):                      # (M,E,cin)
        out = x @ s.W[0]; p = x
        for i in range(1, s.N + 1):
            p = apply_L1(s.K, p); out = out + p @ s.W[i]
        return out

class SNN_Ebli(nn.Module):                  # spectral Simplicial Neural Network (NeurIPS-W 2020)
    """Degree-N Hodge-Laplacian polynomial filters on the edge 1-cochain, LeakyReLU,
    mean-pool over edges + MLP head for complex-level regression."""
    def __init__(s, K, cin, h=32, N=5, layers=3):
        super().__init__(); s.K = K
        d = [cin] + [h] * layers
        s.convs = nn.ModuleList([SimpConv(K, d[i], d[i+1], N) for i in range(layers)])
        s.head = mlp([h, h, 1], act=nn.ReLU); s.act = nn.LeakyReLU(0.1)
    def forward(s, x):                      # (M,E,cin) edge cochain features
        for c in s.convs: x = s.act(c(x))
        return s.head(x.mean(1)).squeeze(-1)


class MPSNLayer(nn.Module):                 # one Bodnar-style cross-dimensional MP layer
    def __init__(s, K, h):
        super().__init__(); s.K = K
        s.eps = nn.Parameter(torch.zeros(4))
        s.self_lin = nn.ModuleList([nn.Linear(h, h) for _ in range(4)])  # V,E,F,T
        s.down_lin = nn.ModuleList([nn.Linear(h, h) for _ in range(3)])  # to E,F,T (boundary)
        s.up_lin   = nn.ModuleList([nn.Linear(h, h) for _ in range(3)])  # to V,E,F (coboundary)
        s.act = nn.LeakyReLU(0.1)
    def forward(s, hV, hE, hF, hT):
        K = s.K
        mV = s.self_lin[0]((1 + s.eps[0]) * hV) + s.up_lin[0](spmm_feat(K['B1'],  hE))
        mE = (s.self_lin[1]((1 + s.eps[1]) * hE) + s.down_lin[0](spmm_feat(K['B1t'],  hV))
              + s.up_lin[1](spmm_feat(K['B2'], hF)))
        mF = (s.self_lin[2]((1 + s.eps[2]) * hF) + s.down_lin[1](spmm_feat(K['cob1'], hE))
              + s.up_lin[2](spmm_feat(K['B3'], hT)))
        mT = s.self_lin[3]((1 + s.eps[3]) * hT) + s.down_lin[2](spmm_feat(K['B3t'], hF))
        return s.act(mV), s.act(mE), s.act(mF), s.act(mT)

class MPSN_SIN(nn.Module):                  # Message-Passing Simplicial Network (Bodnar et al. ICML'21)
    """Signed boundary+coboundary messages across V/E/F/T, GIN-style update,
    per-dimension mean-pool readout. Gauge field enters as edge (1-cochain) features."""
    def __init__(s, K, cin, h=32, layers=3):
        super().__init__(); s.K = K; s.h = h
        s.embedE = nn.Linear(cin, h)
        s.init = nn.Parameter(torch.zeros(3, h))            # learned V,F,T initialisation
        s.layers = nn.ModuleList([MPSNLayer(K, h) for _ in range(layers)])
        s.head = mlp([4 * h, h, 1], act=nn.ReLU)
    def forward(s, x):                                      # (M,E,cin)
        M = x.shape[0]; K = s.K; h = s.h
        hE = s.embedE(x)
        hV = s.init[0].view(1, 1, h).expand(M, K['nV'], h)
        hF = s.init[1].view(1, 1, h).expand(M, K['nF'], h)
        hT = s.init[2].view(1, 1, h).expand(M, K['nT'], h)
        for L in s.layers: hV, hE, hF, hT = L(hV, hE, hF, hT)
        r = torch.cat([hV.mean(1), hE.mean(1), hF.mean(1), hT.mean(1)], -1)
        return s.head(r).squeeze(-1)


# --------------------------------------------------------------------------- #
#  Training (lazy minibatch featurisation, chunked eval, early stopping)       #
# --------------------------------------------------------------------------- #
def r2(pred, y, var): return 1.0 - ((pred - y) ** 2).mean().item() / var

def train(model, cfgs_tr, y_tr, cfgs_va, y_va, cfgs_te, y_te, K, kind,
          steps, lr, wd, mb=256, eval_every=200, patience=25, device="cpu", chunk=1024):
    """Configs live on CPU; minibatches/eval-chunks are moved to GPU and
    featurised on the fly, so VRAM stays flat in M and L.
    Returns (best_train_R2, best_val_R2, best_test_R2) at the best-val checkpoint."""
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    n = cfgs_tr[0].shape[0]
    var_va = y_va.var(unbiased=False).item(); var_te = y_te.var(unbiased=False).item()
    ntr = min(n, 4096); var_tr = y_tr[:ntr].var(unbiased=False).item()

    def predict(cfgs, total):
        outs = []
        for s0 in range(0, total, chunk):
            cb = tuple(c[s0:s0+chunk].to(device) for c in cfgs)
            outs.append(model(featurize(K, cb, kind)).detach())
        return torch.cat(outs)

    best_va, best_te, peak_tr, since = -9.0, -9.0, -9.0, 0
    for s in range(steps):
        idx = torch.randint(0, n, (min(mb, n),))
        cb = tuple(c[idx].to(device) for c in cfgs_tr); yb = y_tr[idx].to(device)
        opt.zero_grad(); ((model(featurize(K, cb, kind)) - yb) ** 2).mean().backward(); opt.step()
        if s % eval_every == 0:
            with torch.no_grad():
                rtr = r2(predict(tuple(c[:ntr] for c in cfgs_tr), ntr), y_tr[:ntr].to(device), var_tr)
                peak_tr = max(peak_tr, rtr)               # PEAK train R2 (memorization probe)
                rv = r2(predict(cfgs_va, y_va.shape[0]), y_va.to(device), var_va)
            if rv > best_va:
                best_va = rv
                with torch.no_grad():
                    best_te = r2(predict(cfgs_te, y_te.shape[0]), y_te.to(device), var_te)
                since = 0
            else:
                since += 1
                if since > patience: break
    return peak_tr, best_va, best_te


def run(K, target, M_list, steps, device, cnn_h=32, seed=0):
    n_te, n_va = 2048, 1024
    fn = cs if target == 'cs' else link
    nf = 1 if target == 'cs' else 2
    print(f"=== target={target}  L={K['L']}  device={device}   (each cell: best train/test R2) ===")
    print(f"{'M':>7} | {'ADJUSTED':>11} | {'FAKE-FLAT':>11} | {'GNN':>11} | {'MPSN-SIN':>11} | {'SNN-Ebli':>11} | {'CNN-3D':>11}")
    pool   = make_configs(K, max(M_list), nf, seed=seed)
    cfgs_va = make_configs(K, n_va, nf, seed=seed + 1)
    cfgs_te = make_configs(K, n_te, nf, seed=seed + 2)
    y_pool = target_chunked(K, pool, fn, device)
    y_va   = target_chunked(K, cfgs_va, fn, device)
    y_te   = target_chunked(K, cfgs_te, fn, device)
    for M in M_list:
        cfgs_tr = tuple(c[:M] for c in pool)
        y_tr_raw = y_pool[:M]; mu, sd = y_tr_raw.mean(), y_tr_raw.std()
        y_tr = (y_tr_raw - mu) / sd; y_va_s = (y_va - mu) / sd; y_te_s = (y_te - mu) / sd
        in_ch = 2 if target == 'cs' else 4
        cols = {}
        for tag in ['adj', 'flat', 'gnn', 'simp', 'snn', 'cnn']:
            torch.manual_seed(1)
            if tag == 'adj':
                m = AdjustedCS(K) if target == 'cs' else AdjustedLink(K)
                kind = 'cs_edge' if target == 'cs' else 'lk_edge'
            elif tag == 'flat':
                m = FakeFlat(K, in_ch, 1 if target == 'cs' else 2)
                kind = 'cs_edge' if target == 'cs' else 'lk_edge'
            elif tag == 'gnn':
                m = GNNVanilla(K, 1) if target == 'cs' else GNNVanilla(K, 2)
                kind = 'cs_gnn' if target == 'cs' else 'lk_gnn'
            elif tag == 'simp':
                m = MPSN_SIN(K, in_ch)                    # Bodnar et al. MPSN/SIN (published)
                kind = 'cs_edge' if target == 'cs' else 'lk_edge'
            elif tag == 'snn':
                m = SNN_Ebli(K, in_ch)
                kind = 'cs_edge' if target == 'cs' else 'lk_edge'
            else:  # cnn
                m = CNN3D(K, 14, h=cnn_h) if target == 'cs' else CNN3D(K, 28, h=cnn_h)
                kind = 'cs_grid' if target == 'cs' else 'lk_grid'
            big = tag in ('gnn', 'simp', 'snn', 'cnn')
            lr = 1e-3 if tag == 'cnn' else 3e-3
            wd = 1e-4 if big else 0.0
            st = steps if big else min(steps, 3000)
            mb = 64 if tag in ('simp', 'snn') else (128 if tag == 'gnn' else 256)
            tr, _, te = train(m, cfgs_tr, y_tr, cfgs_va, y_va_s, cfgs_te, y_te_s, K, kind,
                              steps=st, lr=lr, wd=wd, mb=mb, device=device)
            cols[tag] = (tr, te); del m
            if device == 'cuda': torch.cuda.empty_cache()
        f = lambda p: f"{p[0]:+.2f}/{p[1]:+.2f}"
        print(f"{M:>7} | {f(cols['adj']):>11} | {f(cols['flat']):>11} | {f(cols['gnn']):>11} | "
              f"{f(cols['simp']):>11} | {f(cols['snn']):>11} | {f(cols['cnn']):>11}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--target", choices=["cs", "link"], default="cs")
    ap.add_argument("--M", type=int, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--cnn_h", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gate-only", action="store_true")
    args = ap.parse_args()
    dev = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    K = build_torus_sparse(args.L, device=dev, dtype=torch.float64)
    gate(K)
    if not args.gate_only:
        K32 = cast_complex(K, torch.float32)
        run(K32, args.target, args.M, args.steps, dev, cnn_h=args.cnn_h)
