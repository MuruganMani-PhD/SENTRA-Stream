import numpy as np
class SentraStream:
    """Mirror of SentraStreamFloat32 in SENTRA_Stream_JNCA_Complete.ipynb (Cell 3)."""
    def __init__(s, W=120, L=15, alpha=0.01, eps=1e-6, dtype=np.float32, gate_threshold=None, warmup=100):
        s.W, s.L, s.dtype, s.gate, s.warmup = W, L, dtype, gate_threshold, warmup
        s.alpha, s.eps = dtype(alpha), dtype(eps); s.reset()
    def reset(s):
        dt=s.dtype; s.n=0; s.wn=0; s.mean=dt(0); s.M2=dt(0)
        s.w_buf=np.zeros(s.W,dt); s.w_ptr=0; s.w_sum=dt(0); s.prev=None
        s.dm=dt(0); s.var_d=dt(1); s.l_buf=np.zeros(s.L,dt); s.l_ptr=0; s.Sy=dt(0); s.Sky=dt(0)
    @staticmethod
    def bound(z): return np.tanh(np.abs(z)/3.0)
    def step(s, xr):
        dt=s.dtype; x=dt(xr)
        std = np.sqrt(max(s.M2/dt(s.wn-1), dt(0))) if s.wn>1 else dt(1)
        f_p=s.bound((x-s.mean)/(std+s.eps))
        m_w=min(s.n,s.W); w_mean=(s.w_sum/dt(m_w)) if m_w>0 else s.mean
        f_c=s.bound((w_mean-s.mean)/(std+s.eps))
        dx = dt(0) if s.prev is None else (x-s.prev)
        f_t=s.bound(dx/(np.sqrt(max(s.var_d,dt(0)))+s.eps))
        m_l=min(s.n,s.L)
        if m_l>=2:
            Sk=dt(m_l*(m_l-1)/2); Skk=dt(m_l*(m_l-1)*(2*m_l-1)/6)
            beta=(dt(m_l)*s.Sky-Sk*s.Sy)/(dt(m_l)*Skk-Sk*Sk+s.eps)
        else: beta=dt(0)
        f_ca=s.bound((beta*dt(m_l))/(std+s.eps))
        feats=np.array([f_p,f_c,f_t,f_ca],dtype=dt)
        if s.n<s.warmup or s.gate is None or f_p<=s.gate:
            s.wn+=1; d=x-s.mean; s.mean=s.mean+d/dt(s.wn); s.M2=s.M2+d*(x-s.mean)
        old=s.w_buf[s.w_ptr]; s.w_buf[s.w_ptr]=x; s.w_ptr=(s.w_ptr+1)%s.W
        s.w_sum = np.sum(s.w_buf,dtype=dt) if s.w_ptr==0 else s.w_sum-old+x
        if s.prev is not None:
            dmp=s.dm; s.dm=(dt(1)-s.alpha)*dmp+s.alpha*dx
            s.var_d=(dt(1)-s.alpha)*s.var_d+s.alpha*(dx-s.dm)*(dx-dmp)
        s.prev=x
        if s.n>=s.L:
            yo=s.l_buf[s.l_ptr]; s.Sy=s.Sy-yo+x; s.Sky=s.Sky-s.Sy+x+dt(s.L-1)*x
        else:
            s.Sky=s.Sky+dt(s.n)*x; s.Sy=s.Sy+x
        s.l_buf[s.l_ptr]=x; s.l_ptr=(s.l_ptr+1)%s.L; s.n+=1
        return feats
    def run(s, series):
        s.reset(); return np.array([s.step(v) for v in series])

def load_ibrl(path, max_motes=51, steps=3000):
    import pandas as pd
    cols=['date','time','epoch','moteid','temperature','humidity','light','voltage']
    df=pd.read_csv(path,sep=r'\s+',names=cols,on_bad_lines='skip')
    df=df.dropna(subset=['moteid','temperature','humidity','light','voltage'])
    df['moteid']=df['moteid'].astype(int)
    df=df[(df.moteid>=1)&(df.moteid<=54)&(df.temperature>-10)&(df.temperature<120)&(df.humidity>=0)&(df.humidity<=100)&(df.light>=0)&(df.light<5000)&(df.voltage>1.0)&(df.voltage<3.5)]
    df['ts']=pd.to_datetime(df['date']+' '+df['time'],errors='coerce')
    df=df.dropna(subset=['ts']).sort_values(['moteid','ts'])
    mc=df['moteid'].value_counts()
    valid=sorted(mc[mc>=steps].index[:max_motes])
    out=[]
    for m in valid:
        sub=df[df.moteid==m].iloc[:steps].copy(); sub['step']=np.arange(steps)
        sub=sub.rename(columns={'moteid':'mote','temperature':'temp','humidity':'hum','voltage':'volt'})[['mote','step','temp','hum','light','volt']]
        br=((sub.volt<2.25)&(sub.temp>38.0)).astype(int)
        rs=sub.temp.rolling(15,min_periods=15).std().fillna(1.0)
        sub['natural_fault']=np.maximum(br,(rs<1e-5).astype(int)); out.append(sub)
    return pd.concat(out,ignore_index=True)
