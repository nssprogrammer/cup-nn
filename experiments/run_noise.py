import torch, numpy as np, noise_ood as NO
dev='cuda' if torch.cuda.is_available() else 'cpu'
L,Ntr,Nte=10,800,300; ell_tr,ell_ood=1.0,1.8; sig_tr,keep_tr=0.3,0.5
conds=[('noise sigma=0.8 (50% sens)','te',0.8,0.5),('noise sigma=1.5 (50% sens)','te',1.5,0.5),
       ('sparse 25% sensors (s=0.3)','te',0.3,0.25),('sparse 10% sensors (s=0.3)','te',0.3,0.10),
       ('OOD physics (50% sens)','oo',0.3,0.5),('OOD physics (25% sens)','oo',0.3,0.25),
       ('in-dist (train cond)','te',0.3,0.5)]
acc={c[0]:{'A':[],'C':[],'N':[]} for c in conds}
for seed in [0]:
    Uc_tr=NO.gen_fields(Ntr,L,ell_tr,seed);    ytr=NO.helicity(Uc_tr)
    Uc_te=NO.gen_fields(Nte,L,ell_tr,seed+7);  yte=NO.helicity(Uc_te)
    Uc_oo=NO.gen_fields(Nte,L,ell_ood,seed+11);yoo=NO.helicity(Uc_oo)
    Xtr,Mtr=NO.corrupt(Uc_tr,sig_tr,keep_tr,seed+100)
    torch.manual_seed(seed)
    cup=NO.train(NO.CupNet(),Xtr,Mtr,ytr,dev,steps=220)
    cnn=NO.train(NO.CNN(),   Xtr,Mtr,ytr,dev,steps=220)
    a,b=NO.calib(NO.helicity(Xtr),ytr)
    for name,which,sig,keep in conds:
        U,y=(Uc_te,yte) if which=='te' else (Uc_oo,yoo)
        X,M=NO.corrupt(U,sig,keep,seed+500+int(sig*10)+int(keep*100))
        acc[name]['A'].append(NO.r2(a*NO.helicity(X)+b,y))
        acc[name]['C'].append(NO.r2(NO.predict(cup,X,M,dev),y))
        acc[name]['N'].append(NO.r2(NO.predict(cnn,X,M,dev),y))
def ms(v):import numpy as np;v=np.array(v);return f"{v.mean():.2f}+/-{v.std():.2f}"
print(f"Helicity robustness, R^2 (1 seed shown; multi-seed in notebook, L={L}; trained @ sigma=0.3, 50% sensors, ell=1.0)\n")
print(f"{'test condition':>28} | {'Analytical':>13} | {'Cup-net (ours)':>15} | {'CNN':>13}")
print("-"*78)
for name,*_ in conds:
    print(f"{name:>28} | {ms(acc[name]['A']):>13} | {ms(acc[name]['C']):>15} | {ms(acc[name]['N']):>13}")
