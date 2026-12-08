"""Protocol SWaT (notebook Cell 9): Float32 SENTRA features over the concatenated Normal_v1 + Attack_v0
stream (gate 0.85, warm-up 200), Isolation Forest(100 trees, 50,000 samples, contamination 0.05, rs 42).
Usage: run_swat.py swat.npz out.json"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sentra_core import transform_stream_fast
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, average_precision_score
def point_adjust(y, p):
    q = p.copy(); ins = False; st = 0
    for t in range(len(y)):
        if y[t] == 1 and not ins: ins, st = True, t
        elif y[t] == 0 and ins:
            if p[st:t].any(): q[st:t] = 1
            ins = False
    if ins and p[st:].any(): q[st:] = 1
    return q
def delay(y, p):
    d = []; ins = False; st = 0; hit = None
    for t in range(len(y)):
        if y[t] == 1 and not ins: ins, st, hit = True, t, None
        if ins and y[t] == 1 and p[t] == 1 and hit is None: hit = t - st
        elif y[t] == 0 and ins: d.append(hit if hit is not None else t - st); ins = False
    if ins: d.append(hit if hit is not None else len(y) - st)
    return float(np.mean(d)) if d else 0.0
z = np.load(sys.argv[1], allow_pickle=True); Xtr, Xte, y = z['Xtr'], z['Xte'], z['y']
X = np.vstack([Xtr, Xte]); F = np.zeros((len(X), 4 * X.shape[1]), np.float32)
for d in range(X.shape[1]): F[:, 4*d:4*d+4] = transform_stream_fast(X[:, d], gate_th=0.85, warmup=200)
Ftr, Fte = F[:len(Xtr)], F[len(Xtr):]; out = {}
for name, A, B in [('raw', Xtr, Xte), ('sentra', Ftr, Fte)]:
    m = IsolationForest(n_estimators=100, max_samples=50000, contamination=0.05, random_state=42, n_jobs=-1).fit(A)
    s = -m.decision_function(B); p = (m.predict(B) == -1).astype(int); pa = point_adjust(y, p)
    out[name] = dict(P=precision_score(y, p), R=recall_score(y, p), F1=f1_score(y, p), PA_P=precision_score(y, pa), PA_R=recall_score(y, pa),
                     PA_F1=f1_score(y, pa), ROC_AUC=roc_auc_score(y, s), PR_AUC=average_precision_score(y, s), delay_s=delay(y, p))
    print(name, {k: round(v, 4) for k, v in out[name].items()}, flush=True)
json.dump(out, open(sys.argv[2], 'w'), indent=1)
