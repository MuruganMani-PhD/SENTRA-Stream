import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':9,'savefig.bbox':'tight'})
v=np.array([[.7791,.7834,.7768],[.7812,.7857,.7825],[.7745,.7809,.7780]])
fig,ax=plt.subplots(figsize=(3.8,2.9)); im=ax.imshow(v,cmap='Blues',vmin=0.765,vmax=0.79)
for i in range(3):
    for j in range(3): ax.text(j,i,f'{v[i,j]:.4f}',ha='center',va='center',fontsize=9,color='white' if v[i,j]>0.783 else 'black',fontweight='bold' if (i,j)==(1,1) else None)
ax.set_xticks(range(3)); ax.set_xticklabels(['$L=10$','$L=15$','$L=30$']); ax.set_yticks(range(3)); ax.set_yticklabels(['$W=60$','$W=120$','$W=240$'])
fig.colorbar(im,ax=ax,label='Chronological $F_1$ (SENTRA Core + RF)',shrink=0.9)
fig.savefig('/tmp/work/figs/fig_sensitivity.pdf')
