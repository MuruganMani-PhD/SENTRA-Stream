"""Protocol A sensitivity grid: W x L x alpha, SENTRA Core (16 features) + RF(100, depth 12).
Uses the pure-Python reference class (bit-identical to Cell 3 of the notebook) and
scikit-learn 1.6.1, which reproduces the Table 6 value F1 = 0.7857 at (120, 15, 0.01).
Output: results/sensitivity_grid.csv"""
import sys, os, itertools, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sentra_ref import SentraStream
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
DF = sys.argv[1] if len(sys.argv) > 1 else 'results/df_exp.pkl'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'results/sensitivity_grid.csv'
df = pd.read_pickle(DF); tr = (df.step < 1800).values; te = ~tr; y = df.label.values
def run(cfg):
    W, L, a = cfg
    X = np.zeros((len(df), 16), np.float32)
    for m, g in df.groupby('mote'):
        for d, c in enumerate(['temp', 'hum', 'light', 'volt']):
            X[g.index.values, 4*d:4*d+4] = SentraStream(W=W, L=L, alpha=a, dtype=np.float32, gate_threshold=0.85, warmup=100).run(g[c].values)
    rf = RandomForestClassifier(100, max_depth=12, class_weight='balanced', random_state=42, n_jobs=1).fit(X[tr], y[tr])
    f = f1_score(y[te], rf.predict(X[te])); print(W, L, a, round(f, 4), flush=True)
    return dict(W=W, L=L, alpha=a, F1=f)
if __name__ == '__main__':
    grid = list(itertools.product([60, 120, 240], [10, 15, 30], [0.005, 0.01, 0.05]))
    with Pool(4) as p: res = p.map(run, grid)
    pd.DataFrame(res).to_csv(OUT, index=False)
