"""Clean IBRL exactly as Cell 2 of the notebook and inject anomalies (Cell 4, seed 42).
Usage: python scripts/prepare_ibrl.py data/data.txt.gz results"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sentra_ref import load_ibrl
from sentra_core import inject_balanced_anomalies
raw, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
df = load_ibrl(raw); print(df.shape, 'natural fault frames', int(df.natural_fault.sum()))
df.to_pickle(os.path.join(out, 'ibrl_clean.pkl'))
inject_balanced_anomalies(df, 42).to_pickle(os.path.join(out, 'df_exp.pkl'))
