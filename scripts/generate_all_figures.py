"""Regenerate every manuscript figure (fig1-fig11) at 600 DPI.

Usage (from the package root):
    python scripts/generate_all_figures.py --ibrl-raw data/data.txt.gz --results results --figs figs

Prerequisites: results/ibrl_clean.pkl (prepare_ibrl.py), results/parity.json + .npy files (run_parity.py),
results/sensitivity_grid.csv (run_sensitivity.py). fig1 needs pdflatex with TikZ.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig01_architecture, fig02_channel_decomposition, fig03_window_local, fig04_float32_error, fig05_memory_flops, \
    fig06_seeds_ablation, fig07_confusion, fig08_class_recall, fig09_sensitivity, fig10_battery_case, fig11_compression
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--ibrl-raw', default='data/data.txt.gz')
    ap.add_argument('--results', default='results'); ap.add_argument('--figs', default='figs'); ap.add_argument('--only', nargs='*')
    a = ap.parse_args(); os.makedirs(a.figs, exist_ok=True)
    kw = dict(figdir=a.figs, resdir=a.results, ibrl=os.path.join(a.results, 'ibrl_clean.pkl'), ibrl_raw=a.ibrl_raw)
    mods = [fig01_architecture, fig02_channel_decomposition, fig03_window_local, fig04_float32_error, fig05_memory_flops,
            fig06_seeds_ablation, fig07_confusion, fig08_class_recall, fig09_sensitivity, fig10_battery_case, fig11_compression]
    info = {}
    for m in mods:
        if a.only and not any(o in m.__name__ for o in a.only): continue
        r = m.main(**kw)
        if r: info[m.__name__] = r
    if info:
        json.dump(info, open(os.path.join(a.results, 'figure_checks.json'), 'w'), indent=1); print(json.dumps(info, indent=1))
