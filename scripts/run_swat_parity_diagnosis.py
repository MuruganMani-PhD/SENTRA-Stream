"""Share of SWaT steps whose Float32 feature differs from Float64 by > 0.01, per channel, for the
implementation used in the paper and with exact re-summation of the contextual sums every L steps (Fig. 4b).
Usage: run_swat_parity_diagnosis.py results/swat.npz results/parity_swat_diagnosis.json"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sentra_core import transform_stream_fast, transform_stream_refresh
z = np.load(sys.argv[1], allow_pickle=True); X = np.vstack([z['Xtr'], z['Xte']]); out = {}
for nm, fn in [('plain', transform_stream_fast), ('refresh', transform_stream_refresh)]:
    fr = np.zeros(4); tot = 0; q = []; mx = np.zeros(4)
    for d in range(X.shape[1]):
        a = fn(X[:, d], gate_th=0.85, warmup=200, dtype=np.float32); b = fn(X[:, d], gate_th=0.85, warmup=200, dtype=np.float64)
        e = np.abs(a - b); fr += (e > 1e-2).sum(0); tot += len(e); q.append(np.quantile(e, 0.999, axis=0)); mx = np.maximum(mx, e[1000:].max(0))
    out[nm] = dict(frac_steps_err_gt_1e2=(fr / tot).tolist(), worst_stream_p999=np.max(q, 0).tolist(), max_after_1000=mx.tolist()); print(nm, out[nm])
json.dump(out, open(sys.argv[2], 'w'), indent=1)
