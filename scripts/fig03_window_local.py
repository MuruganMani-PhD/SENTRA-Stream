"""Fig. 3: (a) accumulator magnitude, global vs window-local index; (b) Float32 slope error of a
global-index sliding regression vs the window-local form, on a real IBRL temperature stream."""
import numpy as np, pandas as pd
from figstyle import plt, C, save
def slopes(y, L, dtype, local):
    n = len(y); out = np.zeros(n); y = y.astype(dtype)
    for t in range(n):
        m = min(t, L)
        if m < 2: continue
        w = y[t - m:t]
        j = (np.arange(m) if local else np.arange(t - m, t)).astype(dtype)
        Sj, Sjj, Sy, Sjy = dtype(0), dtype(0), dtype(0), dtype(0)
        for a, b in zip(j, w): Sj += a; Sjj += a * a; Sy += b; Sjy += a * b
        md = dtype(m); out[t] = (md * Sjy - Sj * Sy) / (md * Sjj - Sj * Sj)
    return out
def main(figdir, ibrl=None, **_):
    t = np.arange(1, 1_000_001, dtype=np.float64); glob = (t - 1) * t * (2 * t - 1) / 6.0
    mL = np.minimum(t, 15); loc = (mL - 1) * mL * (2 * mL - 1) / 6
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    a1.loglog(t, glob, color=C[1], label='global: $\\sum_{s<t}s^2$'); a1.loglog(t, loc, color=C[0], label='window-local: $S_{jj}$')
    a1.axhline(2**24, ls='--', color='k', lw=0.8); a1.text(1.5, 2**24 * 2, '$2^{24}$', fontsize=8)
    cross = int(t[np.argmax(glob > 2**24)]); a1.axvline(cross, ls=':', color=C[1]); a1.text(cross * 1.3, 1e12, f't = {cross}', color=C[1], fontsize=8)
    a1.set_xlabel('Global step $t$'); a1.set_ylabel('Accumulator magnitude'); a1.legend(fontsize=7.5, loc='lower right'); a1.set_title('(a) index sums', fontsize=9)
    df = pd.read_pickle(ibrl); y = df[df.mote == df.mote.iloc[0]]['temp'].values[:3000]
    ref = slopes(y, 15, np.float64, True)
    eg = np.abs(slopes(y, 15, np.float32, False) - ref); el = np.abs(slopes(y, 15, np.float32, True) - ref)
    a2.semilogy(np.maximum(eg, 1e-12), lw=0.5, color=C[1], label=f'global index (max {eg.max():.2e})')
    a2.semilogy(np.maximum(el, 1e-12), lw=0.5, color=C[0], label=f'window-local (max {el.max():.2e})')
    a2.set_xlabel('Step $t$ (IBRL temperature, mote 1)'); a2.set_ylabel('|Float32 slope $-$ Float64|'); a2.legend(fontsize=7.5, loc='lower right')
    a2.set_title('(b) sliding OLS slope, $L=15$', fontsize=9)
    fig.tight_layout(); save(fig, f'{figdir}/fig3_window_local_vs_global.pdf')
    return dict(cross=cross, global_max=float(eg.max()), local_max=float(el.max()))
