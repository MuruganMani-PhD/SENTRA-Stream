"""Fig. 1: compile the TikZ architecture diagram to figs/fig1_architecture.pdf (needs pdflatex)."""
import os, shutil, subprocess, tempfile
def main(figdir, **_):
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fig01_architecture.tex')
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(src, d)
        subprocess.run(['pdflatex', '-interaction=nonstopmode', 'fig01_architecture.tex'], cwd=d, check=True, stdout=subprocess.DEVNULL)
        shutil.copy(os.path.join(d, 'fig01_architecture.pdf'), os.path.join(figdir, 'fig1_architecture.pdf'))
    print('wrote', os.path.join(figdir, 'fig1_architecture.pdf'))
