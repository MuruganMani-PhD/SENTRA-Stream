"""Fig. 9: protocol A sensitivity heatmaps over W x L for alpha in {0.005, 0.01, 0.05},
read from results/sensitivity_grid.csv produced by run_sensitivity.py (real runs, no interpolation)."""
import numpy as np, pandas as pd
from figstyle import plt, save
def main(figdir, resdir=None, **_):
    g = pd.read_csv(f'{resdir}/sensitivity_grid.csv'); Ws, Ls, As = [60, 120, 240], [10, 15, 30], [0.005, 0.01, 0.05]
    lo, hi = g.F1.min(), g.F1.max()
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for ax, a in zip(axs, As):
        v = np.array([[g[(g.W == w) & (g.L == l) & np.isclose(g.alpha, a)].F1.iloc[0] for l in Ls] for w in Ws])
        im = ax.imshow(v, cmap='Blues', vmin=lo - 0.01, vmax=hi); ax.grid(False)
        for i in range(3):
            for j in range(3):
                bold = (Ws[i], Ls[j], a) == (120, 15, 0.01)
                ax.text(j, i, f'{v[i, j]:.4f}', ha='center', va='center', fontsize=7.5, fontweight='bold' if bold else 'normal',
                        color='white' if v[i, j] > (lo + hi) / 2 + 0.005 else 'black')
                if bold: ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec='#c55a11', lw=1.8))
        ax.set_xticks(range(3)); ax.set_xticklabels([f'{l}' for l in Ls]); ax.set_yticks(range(3)); ax.set_yticklabels([f'{w}' for w in Ws] if a == As[0] else [])
        ax.set_xlabel('Contextual horizon $L$'); ax.set_title(f'$\\alpha$ = {a}', fontsize=9)
    axs[0].set_ylabel('Collective window $W$')
    fig.colorbar(im, ax=axs, shrink=0.85, label='Protocol A $F_1$'); save(fig, f'{figdir}/fig9_sensitivity.pdf')
