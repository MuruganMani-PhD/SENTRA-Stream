import sys, numpy as np
sys.path.insert(0,'/tmp/work')
from sentra_ref import SentraStream, load_ibrl
df=load_ibrl(sys.argv[1]); df.to_pickle('/tmp/work/ibrl.pkl')
print(df.shape, df.mote.nunique(), 'natural fault frames', df.natural_fault.sum(), 'motes w/ faults', df[df.natural_fault==1].mote.nunique())
s=df[df.mote==df.mote.iloc[0]].temp.values
a=SentraStream(dtype=np.float32).run(s); b=SentraStream(dtype=np.float64).run(s)
err=np.abs(a.astype(np.float64)-b); print('max abs err', err.max()); np.save('/tmp/work/f32err.npy',err)
