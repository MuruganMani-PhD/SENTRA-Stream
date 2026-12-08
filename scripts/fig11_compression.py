"""Fig. 11: IEEE 802.15.4 traffic ratio Gamma_net(eta) = 31 / (80 eta)."""
import numpy as np
from figstyle import plt, C, save
def main(figdir, **_):
    eta = np.linspace(0.02, 1, 500); g = 31 / (80 * eta); fig, ax = plt.subplots(figsize=(6.6, 2.6))
    ax.plot(eta * 100, g, color=C[0], lw=1.4); ax.axhline(1, ls='--', color='k', lw=0.7)
    ax.fill_between(eta * 100, g, 1, where=g > 1, color=C[0], alpha=0.08)
    for e, lab in [(0.05, '7.75$\\times$ at $\\eta$=5%'), (0.176, '2.20$\\times$ at $\\eta$=17.6% (illustrative)'), (0.3875, 'break-even at 38.75%')]:
        v = 31 / (80 * e); ax.plot(e * 100, v, 'o', color=C[1], ms=4); ax.annotate(lab, (e * 100, v), xytext=(8, 6), textcoords='offset points', fontsize=8)
    ax.set_yscale('log'); ax.set_xlabel('Alert transmission rate $\\eta$ (%)'); ax.set_ylabel('$\\Gamma_{net}(\\eta)$')
    save(fig, f'{figdir}/fig11_compression.pdf')
