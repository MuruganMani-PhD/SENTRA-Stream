"""Fig. 4: Float32 vs Float64 parity. (a) IBRL mote-1 temperature, 3,000 steps; (b) SWaT, max over
51 streams per step over the concatenated 944,919-step stream (from run_parity.py outputs)."""
import json, numpy as np
from figstyle import plt, C, save
def envelope(v, k=2000):
    n = len(v) // k * k; return np.arange(0, n, k) + k // 2, v[:n].reshape(-1, k).max(1)
def main(figdir, resdir=None, **_):
    r = json.load(open(f'{resdir}/parity.json'))
    e = np.load(f'{resdir}/ibrl_f32err.npy').max(1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7))
    a1.semilogy(np.maximum(e, 1e-10), lw=0.5, color=C[0]); a1.axhline(e.max(), ls='--', color='k', lw=0.7)
    a1.text(len(e) * 0.98, e.max() * 1.5, f'peak {e.max():.3e}', ha='right', fontsize=8)
    a1.set_ylim(1e-10, 5); a1.set_xlabel('Step $t$ (IBRL temperature, 3,000 steps)'); a1.set_ylabel('|Float32 $-$ Float64|'); a1.set_title('(a) IBRL, mote 1', fontsize=9)
    dg = json.load(open(f'{resdir}/parity_swat_diagnosis.json')); x = np.arange(4); w = 0.38
    p0 = 100 * np.array(dg['plain']['frac_steps_err_gt_1e2']); p1 = 100 * np.array(dg['refresh']['frac_steps_err_gt_1e2'])
    b0 = a2.bar(x - w / 2, p0, w, color=C[1], label='as evaluated (Sec. 4)'); b1 = a2.bar(x + w / 2, p1, w, color=C[0], label='with $L$-step re-summation')
    for b, v in list(zip(b0, p0)) + list(zip(b1, p1)): a2.text(b.get_x() + b.get_width() / 2, v + 0.6, f'{v:.1f}', ha='center', fontsize=7)
    a2.set_xticks(x); a2.set_xticklabels(['$f^P$', '$f^C$', '$f^T$', '$f^{CA}$']); a2.set_ylabel('SWaT steps with error > 0.01 (%)')
    a2.legend(fontsize=7, loc='upper left'); a2.grid(axis='x', visible=False); a2.set_ylim(0, 36)
    a2.set_title('(b) SWaT, 51 streams x 944,919 steps', fontsize=9)
    fig.tight_layout(); save(fig, f'{figdir}/fig4_float32_error.pdf')
