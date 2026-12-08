"""Float32 vs Float64 parity of the SENTRA core channels.
IBRL: first mote temperature stream (3,000 steps), notebook Cell 3 setting (no gate, warm-up 100).
SWaT: every one of the 51 sensor/actuator streams over the concatenated 944,919-step stream
      (Cell 9 setting: gate 0.85, warm-up 200), reported overall and over the 449,919-step test part.
Usage: run_parity.py ibrl.pkl swat.npz out.json"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sentra_core import transform_stream_fast
ib, sw, out = sys.argv[1:4]; res = {}
df = pd.read_pickle(ib); s = df[df.mote == df.mote.iloc[0]]['temp'].values
for gate in (-1.0, 0.85):
    e = np.abs(transform_stream_fast(s, gate_th=gate, warmup=100, dtype=np.float32) - transform_stream_fast(s, gate_th=gate, warmup=100, dtype=np.float64))
    res[f'ibrl_gate{gate}'] = float(e.max())
    if gate < 0: np.save(os.path.join(os.path.dirname(out), 'ibrl_f32err.npy'), e)
z = np.load(sw, allow_pickle=True); X = np.vstack([z['Xtr'], z['Xte']]); ntr = len(z['Xtr'])
for gate in (-1.0, 0.85):
    mx, mx_te, per = 0.0, 0.0, []; step_max = np.zeros(len(X))
    for d in range(X.shape[1]):
        e = np.abs(transform_stream_fast(X[:, d], gate_th=gate, warmup=200, dtype=np.float32) - transform_stream_fast(X[:, d], gate_th=gate, warmup=200, dtype=np.float64))
        per.append(float(e.max())); step_max = np.maximum(step_max, e.max(1))
        mx = max(mx, float(e.max())); mx_te = max(mx_te, float(e[ntr:].max()))
    res[f'swat_gate{gate}'] = dict(max=mx, max_test=mx_te, n_streams=X.shape[1], n_steps=len(X),
                                   median_stream_max=float(np.median(per)), n_streams_above_1em3=int(sum(p > 1e-3 for p in per)),
                                   p999_step=float(np.quantile(step_max, 0.999)))
    np.save(os.path.join(os.path.dirname(out), f'swat_stepmax_gate{gate}.npy'), step_max.astype(np.float32))
    np.save(os.path.join(os.path.dirname(out), f'swat_perstream_gate{gate}.npy'), np.array(per))
json.dump(res, open(out, 'w'), indent=1); print(json.dumps(res, indent=1))
