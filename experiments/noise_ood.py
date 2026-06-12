"""Robustness of a learned-frontend + hard-wired-cup network vs. the standard analytical
estimator and a generic CNN, under NOISE and SPARSE/INCOMPLETE sensing, on kinetic helicity
H=<u,curl u>. Spectral helicity is the exact operator. The cup-net learns phi_theta but keeps
the helicity readout FIXED, and is zero-initialised so it STARTS at the analytical estimator."""
import numpy as np, torch, torch.nn as nn
torch.set_default_dtype(torch.float32)

def _k(L):
    k=torch.fft.fftfreq(L)*L; return torch.meshgrid(k,k,k, indexing="ij")
def gen_fields(N,L,ell,seed):
    """fields with genuine, varying helicity: u = g1*V + g2*curl(V), so H ~ 2*g1*g2*||curl V||^2."""
    g=torch.Generator().manual_seed(seed); KX,KY,KZ=_k(L); k2=KX**2+KY**2+KZ**2
    V=torch.fft.ifftn(torch.fft.fftn(torch.randn(N,3,L,L,L,generator=g),dim=(2,3,4))
                      *torch.exp(-0.5*k2*ell**2),dim=(2,3,4)).real
    V=V/V.std(dim=(1,2,3,4),keepdim=True).clamp_min(1e-6)
    cV=spec_curl(V)
    g1=torch.randn(N,1,1,1,1,generator=g); g2=torch.randn(N,1,1,1,1,generator=g)
    u=g1*V+g2*cV
    return u/u.std(dim=(1,2,3,4),keepdim=True).clamp_min(1e-6)
def spec_curl(u):
    L=u.shape[-1]; KX,KY,KZ=[k.to(u.device) for k in _k(L)]
    U=torch.fft.fftn(u,dim=(2,3,4)); ux,uy,uz=U[:,0],U[:,1],U[:,2]; i=1j
    w=torch.stack([i*(KY*uz-KZ*uy),i*(KZ*ux-KX*uz),i*(KX*uy-KY*ux)],1)
    return torch.fft.ifftn(w,dim=(2,3,4)).real
def helicity(u): return (u*spec_curl(u)).sum(dim=(1,2,3,4))     # FIXED cup readout

def corrupt(U, sigma, keep, seed):
    """additive noise (std sigma) + random per-sample sensor mask keeping fraction `keep`."""
    g=torch.Generator().manual_seed(seed)
    n=sigma*torch.randn(U.shape,generator=g)
    m=(torch.rand(U.shape[0],1,*U.shape[2:],generator=g)<keep).float()
    return (U+n)*m, m                                          # masked, mask

class Denoiser(nn.Module):                                     # phi_theta: 4ch(in)->3ch residual
    def __init__(s,c=12):
        super().__init__()
        s.n=nn.Sequential(nn.Conv3d(4,c,3,padding=1,padding_mode='circular'),nn.GELU(),
                          nn.Conv3d(c,c,3,padding=1,padding_mode='circular'),nn.GELU(),
                          nn.Conv3d(c,3,3,padding=1,padding_mode='circular'))
        nn.init.zeros_(s.n[-1].weight); nn.init.zeros_(s.n[-1].bias)   # identity init
    def forward(s,um,m): return um[:,:3] + s.n(torch.cat([um[:,:3],m],1))
class CupNet(nn.Module):
    def __init__(s):
        super().__init__(); s.d=Denoiser()
        s.a=nn.Parameter(torch.tensor(1.0)); s.b=nn.Parameter(torch.tensor(0.0))
    def forward(s,um,m): return s.a*helicity(s.d(um,m))+s.b     # learned denoise -> FIXED cup (+affine)
class CNN(nn.Module):
    def __init__(s,c=20):
        super().__init__()
        s.f=nn.Sequential(nn.Conv3d(4,c,3,padding=1,padding_mode='circular'),nn.GELU(),
                          nn.Conv3d(c,c,3,padding=1,padding_mode='circular'),nn.GELU(),
                          nn.Conv3d(c,c,3,padding=1,padding_mode='circular'),nn.GELU())
        s.h=nn.Linear(c,1)
    def forward(s,um,m): return s.h(s.f(torch.cat([um[:,:3],m],1)).mean(dim=(2,3,4))).squeeze(-1)

def r2(p,y): return 1-((p-y)**2).mean().item()/(y.var(unbiased=False).item()+1e-9)
def calib(h,y): a=(h*y).sum()/(h*h).sum().clamp_min(1e-9); return a,(y-a*h).mean()

def train(model,Xm,M,y,dev,steps=300,bs=96,lr=1e-3,standardize=False):
    model=model.to(dev); opt=torch.optim.Adam(model.parameters(),lr)
    mu,sd=(y.mean(),y.std()+1e-6)
    for t in range(steps):
        idx=torch.randint(0,len(y),(bs,))
        p=model(Xm[idx].to(dev),M[idx].to(dev)); tgt=y[idx].to(dev)
        loss=((p-tgt)**2).mean()/sd**2
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
    return model
@torch.no_grad()
def predict(model,Xm,M,dev,bs=96):
    return torch.cat([model(Xm[i:i+bs].to(dev),M[i:i+bs].to(dev)).cpu() for i in range(0,len(Xm),bs)])
