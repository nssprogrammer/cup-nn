import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size':11,'font.family':'serif','axes.linewidth':0.8,
                     'figure.dpi':150,'savefig.bbox':'tight'})

# ---- Figure 1: Phase A generalization gap (test R2 vs M) ----
M = np.array([64,256,1024,4096,16384])
series = {
 'Adjusted cup (ours)': ([0.99,0.99,0.99,0.99,0.99],'o-','#1b4965',2.4),
 'CNN-3D':              ([-0.01,-0.00,0.00,0.08,0.21],'s--','#c1121f',1.6),
 r'$\kappa{=}0$ (fake-flat)':([-0.07,-0.07,-0.14,-0.01,0.00],'^--','#6a4c93',1.6),
 'MPSN':               ([-0.03,-0.00,-0.00,0.00,-0.00],'v:','#2a9d8f',1.3),
 'SNN':                ([-0.03,-0.00,-0.00,-0.00,-0.00],'D:','#e09f3e',1.3),
 'GNN':                ([-0.01,0.00,-0.00,-0.00,-0.00],'P:','#8d99ae',1.3),
}
fig,ax=plt.subplots(figsize=(6.2,4.0))
for name,(y,st,c,lw) in series.items():
    ax.plot(M,y,st,color=c,lw=lw,ms=5,label=name)
ax.axhline(0,color='k',lw=0.6,alpha=0.4)
ax.set_xscale('log'); ax.set_xticks(M); ax.set_xticklabels(M)
ax.set_xlabel('training set size $M$'); ax.set_ylabel('test $R^2$')
ax.set_ylim(-0.25,1.07); ax.set_title('Phase A: 3D Chern--Simons (non-convolutional cup)',fontsize=11)
ax.legend(fontsize=8,loc='center',framealpha=0.96)
ax.grid(True,alpha=0.25,lw=0.5)
fig.savefig('fig_phaseA.pdf'); plt.close(fig)

# ---- Figure 2: Haldane resolution sweep + gauge scramble ----
fig,(a1,a2)=plt.subplots(1,2,figsize=(8.4,3.7),gridspec_kw={'width_ratios':[1.4,1]})
L=np.array([64,96,128])
a1.plot(L,[83.0,92.8,96.2],'o-',color='#1b4965',lw=2.4,ms=6,label='Adjusted cup (ours)')
a1.plot(L,[45.6,55.9,66.2],'s--',color='#c1121f',lw=1.7,ms=5,label='CNN (fair, test)')
a1.plot(L,[16.1,16.1,16.1],'^:',color='#6a4c93',lw=1.4,ms=5,label=r'$\kappa{=}0$ (fake-flat)')
a1.axhline(15.2,color='k',lw=0.8,ls=(0,(1,1)),alpha=0.6,label='majority')
a1.set_xticks(L); a1.set_xlabel('lattice resolution $L$'); a1.set_ylabel('test accuracy (%)')
a1.set_ylim(0,100); a1.set_title('Resolution sweep (natural gauge)',fontsize=10.5)
a1.legend(fontsize=7.8,loc='center',bbox_to_anchor=(0.5,0.30),framealpha=0.96); a1.grid(True,alpha=0.25,lw=0.5)
# scramble bars (L=96)
labels=['Adjusted\ncup','CNN','majority']; vals=[94.8,15.0,14.1]; cols=['#1b4965','#c1121f','#8d99ae']
a2.bar(labels,vals,color=cols,width=0.62,edgecolor='k',lw=0.6)
for i,v in enumerate(vals): a2.text(i,v+2,f'{v:.1f}',ha='center',fontsize=9)
a2.set_ylim(0,100); a2.set_ylabel('test accuracy (%)')
a2.set_title('Gauge scramble ($L{=}96$)',fontsize=10.5); a2.grid(True,axis='y',alpha=0.25,lw=0.5)
fig.savefig('fig_haldane.pdf'); plt.close(fig)
print("figures written:", __import__('os').listdir('.'))
