"""Fig. 6: protocol B per-seed F1 and mean +- s.d., re-run with the released G1/G2 code
(SENTRA_Stream_JNCA_Unified.ipynb section 11; outputs/ibrl_seed_results_revision_G1_G2.csv)."""
import numpy as np
from figstyle import plt, save
SEEDS = [42, 43, 44, 45, 46]
F1 = {'Raw RF': [0.3038, 0.4659, 0.3326, 0.3488, 0.4011],
      'SENTRA Core': [0.4159, 0.4237, 0.3696, 0.5106, 0.4673],
      'SENTRA + Spatial': [0.5815, 0.6667, 0.5584, 0.6826, 0.6007],
      'SENTRA + Spatial + Trust': [0.5223, 0.5242, 0.4602, 0.5424, 0.3466]}
COL = ['#808080', '#1f4e79', '#c55a11', '#7030a0']
def main(figdir, **_):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={'width_ratios': [1.8, 1]})
    x = np.arange(5); w = 0.2
    for i, (k, v) in enumerate(F1.items()): a1.bar(x + (i - 1.5) * w, v, w, color=COL[i], label=k)
    a1.set_xticks(x); a1.set_xticklabels([f'Seed {s}' for s in SEEDS]); a1.set_ylim(0, 0.8); a1.set_ylabel('$F_1$ (protocol B)')
    a1.legend(ncol=2, fontsize=7, loc='upper left'); a1.grid(axis='x', visible=False); a1.set_title('(a) per seed', fontsize=9)
    m = [np.mean(v) for v in F1.values()]; s = [np.std(v, ddof=1) for v in F1.values()]
    a2.bar(range(4), m, yerr=s, color=COL, capsize=3)
    for i, (mm, ss) in enumerate(zip(m, s)): a2.text(i, mm + ss + 0.02, f'{mm:.3f}', ha='center', fontsize=7.5)
    a2.set_xticks(range(4)); a2.set_xticklabels(['Raw', 'Core', '+Spat.', '+Trust']); a2.set_ylim(0, 0.8)
    a2.set_title('(b) mean $\\pm$ s.d. (5 seeds)', fontsize=9); a2.grid(axis='x', visible=False)
    fig.tight_layout(); save(fig, f'{figdir}/fig6_seeds_ablation.pdf')
