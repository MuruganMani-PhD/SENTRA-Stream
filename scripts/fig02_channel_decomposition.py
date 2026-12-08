"""Fig. 2: channel decomposition on an illustrative synthetic temperature trace, computed with the
reference transform (W=120, L=15, alpha=0.01, gate 0.85, warm-up 100). Synthetic by design; not a result."""
import numpy as np
from figstyle import plt, C, save
from sentra_ref import SentraStream
def main(figdir, **_):
    rng = np.random.default_rng(7); n = 1400; x = 21.0 + 0.12 * rng.standard_normal(n)
    x[300] += 2.5                                   # point spike
    x[500:650] += 0.9                               # collective level shift (step edges at 500 and 650)
    x[900:960] += np.linspace(0, 1.4, 60)           # contextual ramp
    x[960:1100] += 1.4
    f = SentraStream(gate_threshold=0.85, warmup=100).run(x)
    fig, ax = plt.subplots(5, 1, figsize=(6.8, 6.2), sharex=True)
    ax[0].plot(x, lw=0.6, color='k'); ax[0].set_ylabel('$x_t$ ($^\\circ$C)')
    for a, (lo, hi, lab) in zip([ax[0]] * 3, [(298, 302, 'spike'), (500, 650, 'level shift'), (900, 960, 'ramp')]):
        a.axvspan(lo, hi, color='orange', alpha=0.15, lw=0); a.text((lo + hi) / 2, x.max() + 0.1, lab, ha='center', fontsize=7.5)
    names = ['$f^P$ point', '$f^C$ collective', '$f^T$ temporal', '$f^{CA}$ contextual']
    for k in range(4):
        ax[k + 1].plot(f[:, k], lw=0.7, color=C[k]); ax[k + 1].set_ylim(0, 1.05); ax[k + 1].set_ylabel(names[k])
    ax[-1].set_xlabel('Step $t$ (illustrative synthetic trace)')
    fig.align_ylabels(ax); fig.tight_layout(h_pad=0.3); save(fig, f'{figdir}/fig2_channel_decomposition.png')
