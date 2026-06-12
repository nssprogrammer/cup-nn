import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({'font.size':11,'font.family':'serif','figure.dpi':150,'savefig.bbox':'tight'})
conds=['in-distribution','noise $\\sigma{=}1.5$','OOD physics','sparse 25%']
A=[0.98,0.61,0.96,0.43]; Ae=[0.00,0.02,0.01,0.00]
C=[0.99,0.94,0.98,0.52]; Ce=[0.00,0.01,0.00,0.03]
N=[0.99,0.94,0.91,0.65]; Ne=[0.00,0.01,0.02,0.01]
x=np.arange(len(conds)); w=0.26
fig,ax=plt.subplots(figsize=(7.4,3.9))
ax.bar(x-w,A,w,yerr=Ae,capsize=2.5,label='Analytical estimator',color='#8d99ae',edgecolor='k',lw=0.5)
ax.bar(x  ,C,w,yerr=Ce,capsize=2.5,label='Cup-net (ours)',       color='#1b4965',edgecolor='k',lw=0.5)
ax.bar(x+w,N,w,yerr=Ne,capsize=2.5,label='CNN',                  color='#c1121f',edgecolor='k',lw=0.5)
for i,(a,c,n) in enumerate(zip(A,C,N)):
    for dx,v in [(-w,a),(0,c),(w,n)]: ax.text(i+dx,v+0.035,f'{v:.2f}',ha='center',fontsize=7.3)
ax.set_xticks(x); ax.set_xticklabels(conds); ax.set_ylabel('test $R^2$'); ax.set_ylim(0,1.12)
ax.axhline(0,color='k',lw=0.6)
ax.set_title('Helicity under corruption (5 seeds): cup-net vs. estimator vs. CNN',fontsize=10.5)
ax.legend(fontsize=8.5,loc='lower left',framealpha=0.96); ax.grid(True,axis='y',alpha=0.25,lw=0.5)
fig.savefig('fig_robust.pdf'); print("fig_robust.pdf regenerated with 5-seed numbers + error bars")
