"""Fig. 5: per-node Float32 state (Table 4) and analytical FLOPs per channel (Table 5)."""
from figstyle import plt, C, save
def main(figdir, **_):
    comp = ['Welford (3D)', 'Ring buffer (WD)', 'Ring sum (D)', 'EWMA (3D)', 'Local OLS ((4+L)D)', 'Trust history (H)', 'Neighbour buf. (5D)']
    b32 = [48, 1920, 16, 48, 304, 200, 80]; cols = [C[0]] * 5 + [C[4]] * 2
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={'width_ratios': [1.7, 1]})
    a1.barh(comp[::-1], b32[::-1], color=cols[::-1])
    for i, v in enumerate(b32[::-1]): a1.text(v + 25, i, f'{v} B', va='center', fontsize=7.5)
    a1.set_xlabel('Float32 bytes per node'); a1.set_xlim(0, 2350); a1.grid(axis='y', visible=False)
    a1.text(1050, 1.0, 'core 2,336 B (2.28 KiB)\nfull 2,616 B (2.55 KiB)', fontsize=8, color=C[0])
    fl = [11, 6, 12, 16]; a2.bar(['$f^P$', '$f^C$', '$f^T$', '$f^{CA}$'], fl, color=C[:4])
    for i, v in enumerate(fl): a2.text(i, v + 0.3, str(v), ha='center', fontsize=8)
    a2.set_ylabel('FLOPs / sample / modality'); a2.set_title('45 D = 180 FLOPs ($D=4$)', fontsize=9); a2.grid(axis='x', visible=False)
    fig.tight_layout(); save(fig, f'{figdir}/fig5_memory_flops.pdf')
