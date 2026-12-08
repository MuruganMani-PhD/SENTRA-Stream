import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/tmp/work'); from sentra_ref import SentraStream
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','axes.grid':True,'grid.alpha':0.25})
C=['#1f4e79','#c55a11','#548235','#7030a0','#808080']
out='/tmp/work/figs/'
# ---- F-C Float32 error
err=np.load('/tmp/work/f32err.npy'); names=['$f^P$','$f^C$','$f^T$','$f^{CA}$']
fig,ax=plt.subplots(figsize=(6.6,2.6))
e=np.clip(err.max(axis=1),1e-10,None)
ax.semilogy(e,lw=0.6,color=C[0],label='max over the four channels')
ax.axhline(err.max(),ls='--',color='k',lw=0.7); ax.text(len(err)*0.99,err.max()*1.3,f'peak = {err.max():.3e}',ha='right',va='bottom',fontsize=8)
ax.set_ylim(1e-10,1e-2); ax.set_xlabel('Stream step $t$ (IBRL temperature, first mote)'); ax.set_ylabel('|Float32 $-$ Float64|')
ax.legend(frameon=False,loc='lower right'); fig.savefig(out+'fig_float32_error.pdf'); plt.close()
# ---- F-B window-local vs global index
t=np.arange(1,1_000_001)
glob=(t-1)*t*(2*t-1)/6.0  # sum_{s=0}^{t-1} s^2
fig,ax=plt.subplots(figsize=(6.6,2.6))
ax.loglog(t,glob,color=C[1],label='Global index: $\\sum_{s<t} s^2$')
ax.loglog(t,np.where(t<15,(np.minimum(t,15)-1)*np.minimum(t,15)*(2*np.minimum(t,15)-1)/6,1015),color=C[0],label='Window-local index: $S_{jj}$ ($L=15$)')
ax.axhline(2**24,ls='--',color='k',lw=0.8); ax.text(1.5,2**24*1.6,'$2^{24}$: last integer exact in Float32',fontsize=8)
cross=t[np.argmax(glob>2**24)]; ax.axvline(cross,ls=':',color=C[1],lw=0.8); ax.text(cross*1.15,10,f'$t={cross}$',color=C[1],fontsize=8)
ax.set_xlabel('Global step $t$'); ax.set_ylabel('Accumulator magnitude'); ax.legend(frameon=False,loc='lower right')
fig.savefig(out+'fig_window_local.pdf'); plt.close(); print('global crosses 2^24 at t=',cross)
# ---- F-D memory breakdown (Table 3) + FLOPs (Table 5)
comp=['Welford\n(3D)','Ring buffer\n(WD)','Ring sum\n(D)','EWMA\n(3D)','Local OLS\n((4+L)D)','Trust\nhistory (H)','Neighbour\nbuffer (5D)']
b32=[48,1920,16,48,304,200,80]
fig,(a1,a2)=plt.subplots(1,2,figsize=(7.0,3.6),gridspec_kw={'width_ratios':[1.6,1]})
cols=[C[0]]*5+[C[4]]*2
a1.barh(comp[::-1],b32[::-1],color=cols[::-1])
for i,v in enumerate(b32[::-1]): a1.text(v+25,i,f'{v} B',va='center',fontsize=7.5)
a1.set_xlabel('Float32 bytes per node ($D=4$, $W=120$, $L=15$, $H=50$)'); a1.set_xlim(0,2300)
a1.text(1150,1.1,'core: 2,336 B (2.28 KiB)\nfull: 2,616 B (2.55 KiB)',fontsize=8,color=C[0]); a1.grid(axis='y',visible=False)
ch=['$f^P$','$f^C$','$f^T$','$f^{CA}$']; fl=[11,6,12,16]
a2.bar(ch,fl,color=C[:4]); a2.set_ylabel('FLOPs per sample per modality')
for i,v in enumerate(fl): a2.text(i,v+0.3,str(v),ha='center',fontsize=8)
a2.set_title('Total: 45 $\\times$ D = 180 FLOPs',fontsize=8.5); a2.grid(axis='x',visible=False)
fig.tight_layout(); fig.savefig(out+'fig_memory_flops.pdf'); plt.close()
# ---- F-E per-class recall (Table 9)
cls=['Point\n(702)','Spatial\n(108)','Temporal\n(612)','Collective\n(1,448)','Contextual\n(2,244)']
core=[100.00,96.30,96.41,91.16,94.47]; sp=[99.72,100.00,97.55,89.30,95.59]
x=np.arange(5); w=0.36
fig,ax=plt.subplots(figsize=(6.6,2.6))
b1=ax.bar(x-w/2,core,w,color=C[0],label='SENTRA Core'); b2=ax.bar(x+w/2,sp,w,color=C[1],label='SENTRA + Spatial')
for b,v in list(zip(b1,core))+list(zip(b2,sp)): ax.text(b.get_x()+b.get_width()/2,v+0.3,f'{v:.2f}',ha='center',fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(cls); ax.set_ylim(85,102); ax.set_ylabel('Recall at $T=0.1528$ (%)')
ax.legend(frameon=False,ncol=2,loc='lower left'); ax.grid(axis='x',visible=False); fig.savefig(out+'fig_class_recall.pdf'); plt.close()
# ---- F-F compression
eta=np.linspace(0.02,1,500); g=31/(80*eta)
fig,ax=plt.subplots(figsize=(6.6,2.6))
ax.plot(eta*100,g,color=C[0]); ax.axhline(1,ls='--',color='k',lw=0.7)
ax.fill_between(eta*100,g,1,where=g>1,color=C[0],alpha=0.08)
for e,lab in [(0.05,'7.75$\\times$ at 5%'),(0.176,'2.20$\\times$ at 17.6%'),(0.3875,'break-even at 38.75%')]:
    v=31/(80*e); ax.plot(e*100,v,'o',color=C[1],ms=4); ax.annotate(lab,(e*100,v),xytext=(8,6),textcoords='offset points',fontsize=8)
ax.set_yscale('log'); ax.set_xlabel('Alert transmission rate $\\eta$ (%)'); ax.set_ylabel('$\\Gamma_{net}(\\eta)=31/(80\\eta)$')
fig.savefig(out+'fig_compression.pdf'); plt.close()
# ---- F-G tail battery-decay case study
cols_=['date','time','epoch','moteid','temperature','humidity','light','voltage']
raw=pd.read_csv(sys.argv[1],sep=r'\s+',names=cols_,on_bad_lines='skip').dropna()
raw['moteid']=raw['moteid'].astype(int)
raw=raw[(raw.moteid.between(1,54))&(raw.temperature.between(-10,120))&(raw.humidity.between(0,100))&(raw.light.between(0,5000))&(raw.voltage.between(1.0,3.5))]
tails=[]
for m,gp in raw.groupby('moteid'):
    if len(gp)>=3000:
        sub=gp.iloc[-3000:].copy(); sub['mote']=m; sub['step']=np.arange(3000)
        bf=((sub.voltage<2.25)&(sub.temperature>35.0)).astype(int)
        sf=(sub.temperature.rolling(15,min_periods=15).std().fillna(1.0)<1e-5).astype(int)
        sub['nf']=np.maximum(bf,sf); tails.append(sub)
dt_=pd.concat(tails,ignore_index=True)
per=dt_.groupby('mote').nf.sum(); print('tail fault frames',dt_.nf.sum(),'motes',(per>0).sum())
m=per.idxmax(); sub=dt_[dt_.mote==m]; print('case mote',m,'faults',per.max())
fT=SentraStream(gate_threshold=0.85,warmup=100).run(sub.temperature.values)
fig,ax=plt.subplots(3,1,figsize=(6.8,5.0),sharex=True)
s=sub.step.values; f=sub.nf.values.astype(bool)
for a in ax:
    a.fill_between(s,0,1,where=f,transform=a.get_xaxis_transform(),color='red',alpha=0.12,lw=0)
ax[0].plot(s,sub.voltage,color=C[2],lw=0.8); ax[0].set_ylabel('Voltage (V)'); ax[0].axhline(2.25,ls='--',color='k',lw=0.6)
ax[1].plot(s,sub.temperature,color=C[1],lw=0.8); ax[1].set_ylabel('Temp. ($^\\circ$C)')
for k,nm in [(0,'$f^P$ (point)'),(1,'$f^C$ (collective)')]: ax[2].plot(s,fT[:,k],lw=0.9,color=C[k],label=nm)
ax[2].set_ylabel('Temp. features'); ax[2].set_xlabel(f'Step within final 3,000 readings of mote {m} (shaded: labelled natural fault)'); ax[2].legend(ncol=2,frameon=False,fontsize=7.5,loc='upper right'); ax[2].set_ylim(0,1.15)
fig.tight_layout(); fig.savefig(out+'fig_battery_case.pdf'); plt.close()
