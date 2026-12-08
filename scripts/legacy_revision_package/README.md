# Scripts from the earlier revision package (kept for traceability)

These five files are copied unchanged from `SENTRA_JNCA_revision_package.zip`. They are superseded by the
modular scripts one level up (`generate_all_figures.py` and `fig01`-`fig11`).

* `fig_sens.py` draws the old 3 x 3 W x L sensitivity heatmap from hard-coded values. Those values could not be
  reproduced from the released code (only the default cell, 0.7857, matches). The paper now uses the measured
  27-run W x L x alpha grid (`../run_sensitivity.py`, `../../results/sensitivity_grid.csv`, Fig. 9).
* `step1.py`, `sentra_ref.py`, `figs.py`, `fig_more.py` are the earlier figure/parity scripts; their outputs are
  reproduced by the new modular scripts.
