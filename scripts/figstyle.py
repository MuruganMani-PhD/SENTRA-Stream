"""Shared Matplotlib style: 600 DPI, serif, bold axis labels."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 9, 'axes.labelweight': 'bold', 'axes.titleweight': 'bold',
    'axes.labelsize': 9.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.alpha': 0.25, 'savefig.dpi': 600, 'figure.dpi': 150,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42, 'legend.frameon': False})
C = ['#1f4e79', '#c55a11', '#548235', '#7030a0', '#808080']
def save(fig, path):
    fig.savefig(path, dpi=600); plt.close(fig); print('wrote', path)
