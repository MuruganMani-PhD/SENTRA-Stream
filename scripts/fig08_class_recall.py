"""Fig. 8: per-class recall at T = 0.1528 (protocol A-T)."""
import numpy as np
from figstyle import plt, C, save
def main(figdir, **_):
    cls = ['Point\n(702)', 'Spatial\n(108)', 'Temporal\n(612)', 'Collective\n(1,448)', 'Contextual\n(2,244)']
    core = [100.00, 96.30, 96.41, 91.16, 94.47]; sp = [99.72, 100.00, 97.55, 89.30, 95.59]
    x = np.arange(5); w = 0.36; fig, ax = plt.subplots(figsize=(6.8, 2.7))
    b1 = ax.bar(x - w / 2, core, w, color=C[0], label='SENTRA Core'); b2 = ax.bar(x + w / 2, sp, w, color=C[1], label='SENTRA + Spatial')
    for b, v in list(zip(b1, core)) + list(zip(b2, sp)): ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f'{v:.2f}', ha='center', fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(cls); ax.set_ylim(85, 102.5); ax.set_ylabel('Recall at $T=0.1528$ (%)')
    ax.legend(ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.16)); ax.grid(axis='x', visible=False); save(fig, f'{figdir}/fig8_class_recall.pdf')
