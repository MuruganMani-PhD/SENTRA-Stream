import numpy as np, matplotlib, sys
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','axes.grid':True,'grid.alpha':0.25})
C=['#808080','#1f4e79','#c55a11','#7030a0']
# per-seed F1 from SENTRA_Stream_G1_G2_Code.ipynb (saved output, cell 14)
seeds=[42,43,44,45,46]
d={'Raw RF':[0.3038,0.4659,0.3326,0.3488,0.4011],
   'SENTRA Core (4-ch)':[0.4073,0.4999,0.4083,0.4544,0.4196],
   'SENTRA + Spatial (5-ch)':[0.6167,0.6666,0.5482,0.6845,0.6108],
   'SENTRA + Spatial + Trust':[0.5035,0.4774,0.4766,0.5234,0.3536]}
for k,v in d.items(): print(k, f'{np.mean(v):.3f} +- {np.std(v,ddof=1):.3f}')
fig,ax=plt.subplots(figsize=(6.8,2.8)); x=np.arange(5); w=0.2
for i,(k,v) in enumerate(d.items()):
    ax.bar(x+(i-1.5)*w,v,w,color=C[i],label=k)
ax.set_xticks(x); ax.set_xticklabels([f'Seed {s}' for s in seeds]); ax.set_ylim(0,0.8); ax.set_ylabel('$F_1$ (all five classes)')
ax.legend(frameon=False,ncol=2,fontsize=7.5,loc='upper left'); ax.grid(axis='x',visible=False)
fig.savefig('/tmp/work/figs/fig_seeds.pdf'); plt.close()
im=Image.open(sys.argv[1]); w_,h_=im.size; im.crop((int(w_*0.535),0,w_,h_)).save('/tmp/work/figs/fig_sensitivity.png')
