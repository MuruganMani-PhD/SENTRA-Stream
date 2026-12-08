"""Cell 8 loader: SWaT Normal_v1 / Attack_v0 xlsx -> numpy (.npz cache)."""
import sys, numpy as np, pandas as pd
norm, atk, out = sys.argv[1], sys.argv[2], sys.argv[3]
dn = pd.read_excel(norm, header=1); da = pd.read_excel(atk, header=1)
dn.columns = [str(c).strip() for c in dn.columns]; da.columns = [str(c).strip() for c in da.columns]
lbl = [c for c in da.columns if 'Normal/Attack' in c][0]
y = (da[lbl].astype(str).str.strip() != 'Normal').astype(int).values
drop = [c for c in da.columns if 'Timestamp' in c or 'Normal/Attack' in c]
feat = [c for c in da.columns if c not in drop]
Xtr = dn[feat].apply(pd.to_numeric, errors='coerce').fillna(0.0).values
Xte = da[feat].apply(pd.to_numeric, errors='coerce').fillna(0.0).values
print(Xtr.shape, Xte.shape, y.mean())
np.savez(out, Xtr=Xtr, Xte=Xte, y=y, feat=np.array(feat))
