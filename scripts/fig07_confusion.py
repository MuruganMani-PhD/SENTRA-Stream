"""Fig. 7: confusion matrices at T = 0.1528 (protocol A-T; counts from notebook Cell 5 output)."""
import numpy as np
from figstyle import plt, save
CM = {'SENTRA Core (4 ch)': (51816, 4270, 278, 4836), 'SENTRA + Spatial (5 ch)': (51631, 4455, 271, 4843)}
def main(figdir, **_):
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
    for ax, (name, (tn, fp, fn, tp)) in zip(axs, CM.items()):
        m = np.array([[tn, fp], [fn, tp]]); r = m / m.sum(1, keepdims=True)
        ax.imshow(r, cmap='Blues', vmin=0, vmax=1); ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{m[i, j]:,}\n({100 * r[i, j]:.1f}%)', ha='center', va='center', fontsize=9, fontweight='bold', color='white' if r[i, j] > 0.5 else 'black')
        ax.set_xticks([0, 1]); ax.set_xticklabels(['Normal', 'Anomaly']); ax.set_yticks([0, 1]); ax.set_yticklabels(['Normal', 'Anomaly'])
        ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(name, fontsize=9)
    fig.tight_layout(); save(fig, f'{figdir}/fig7_confusion_matrices.png')
