# SENTRA-Stream — JNCA submission package

**Manuscript:** *SENTRA-Stream: Training-Free Multi-Scale Feature Transformation for Low-Memory Edge Anomaly Detection in IoT Networks*
**Authors:** Murugan M, R. Sakthivel (corresponding author, r.sakthivel@vit.ac.in), School of Computer Science and Engineering, Vellore Institute of Technology, Chennai 600127, India.
**Target journal:** Journal of Network and Computer Applications (Elsevier), article type: Research paper.

```
SENTRA_JNCA_Final_Package/
├── 01_Elsevier_Portal_Upload/      files for Editorial Manager
│   ├── manuscript.tex / .pdf / .bbl  cas-sc single column, 23 pages
│   ├── sentra-refs.bib               52 entries, A–Z, Author–Year (cas-model2-names)
│   ├── highlights.txt                5 bullets, 79–81 characters each
│   ├── graphical_abstract.pdf        16:9 vector
│   ├── cover_letter.tex / .pdf / .txt
│   ├── credit_author_statement.txt
│   ├── cas-sc.cls, cas-common.sty, cas-model2-names.bst
│   └── figs/                         fig1–fig11 (PDF vector or 600 DPI PNG)
├── 02_Code_and_Notebooks/          for GitHub / Zenodo
│   ├── SENTRA_Stream_JNCA_Unified.ipynb
│   ├── scripts/                      figure + experiment scripts (see below)
│   ├── results/                      CSV/JSON outputs used by the figures
│   └── esp32_wokwi_prototype/        simulated ESP32 sketch (Wokwi)
└── README.md
```

## 1. Compile the manuscript

From `01_Elsevier_Portal_Upload/`:

```
pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript
```

This command finishes with zero LaTeX/BibTeX warnings, zero undefined references, and no overfull or underfull boxes. It needs TeX Live 2023 or newer with `cm-super`; `fix-cm`, `silence`, `algorithmicx` and `tabularx` are standard packages. Two notes:

* `manuscript.bbl` is included, as Elsevier recommends. If you delete it, the first run has no citations yet, page breaks move on the third pass, and LaTeX prints “Label(s) may have changed”. One more `pdflatex manuscript` clears it. No `\pageref` is used, so the PDF itself is not affected.
* The cas-sc template always produces an empty 117 pt overfull box inside `\maketitle` (it does so even in a minimal document). `\hfuzz` is relaxed for that single box (see the comment in `manuscript.tex`). Two template messages about empty hyperref anchors are filtered with `silence`.

## 2. Elsevier portal upload checklist

1. Article type: Research paper. Enter the title, the abstract (from `manuscript.tex`) and the 7 keywords.
2. Authors: Murugan M (ORCID 0009-0004-4521-2979, murugan.m@vit.ac.in); R. Sakthivel (ORCID 0000-0001-8613-703X, r.sakthivel@vit.ac.in, corresponding author). Single affiliation: School of CSE, VIT Chennai 600127, Tamil Nadu, India.
3. Upload these files with these item types:
   * Manuscript: `manuscript.tex`, plus `manuscript.pdf` as the reference PDF
   * LaTeX supporting files: `sentra-refs.bib`, `manuscript.bbl`, `cas-sc.cls`, `cas-common.sty`, `cas-model2-names.bst`
   * Figures: everything in `figs/`
   * Highlights: `highlights.txt`
   * Graphical abstract: `graphical_abstract.pdf`
   * Cover letter: `cover_letter.pdf`
   * CRediT statement: `credit_author_statement.txt`
   * Supplementary material: a zip of `02_Code_and_Notebooks/` (exclude any SWaT data)
4. Declarations are in the manuscript: competing interests, funding, generative AI, data and code availability, and acknowledgements (iTrust SUTD for SWaT). **Before submitting, confirm the funding statement** (it currently says no specific grant).
5. After acceptance, replace the "will be deposited on acceptance" sentence with the real repository/Zenodo DOI.

## 3. Reproduce the results

### Environment

```
python -m venv venv && . venv/bin/activate
pip install numpy pandas scipy matplotlib numba openpyxl scikit-learn==1.6.1 nbformat nbclient ipykernel
```

**scikit-learn 1.6.1 is required for exact numbers.** With it, protocol A gives Core F1 0.7857 and A-T F1 0.6802 (TP 4836 / FN 278 / FP 4270 / TN 51816), and SWaT matches Table 12 to the last digit. scikit-learn 1.5.2 gives 0.7802 for the same features.

### Data (not redistributed)

* IBRL: `data.txt.gz` from http://db.csail.mit.edu/labdata/labdata.html
* SWaT: `SWaT_Dataset_Normal_v1.xlsx` and `SWaT_Dataset_Attack_v0.xlsx`, available on request from iTrust, SUTD

Put them in `02_Code_and_Notebooks/data/`, or set `SENTRA_DATA=/path/to/folder`.

### Notebook (Colab or local)

Open `SENTRA_Stream_JNCA_Unified.ipynb` and run all cells. Every section states the values it should print. The switches in cell 2 are:

* `SENTRA_GRID=0` skips the 27-run sensitivity grid
* `SENTRA_B_FIVE=0` runs protocol B with seed 42 only

### Scripts (from `02_Code_and_Notebooks/`)

```
python scripts/prepare_ibrl.py data/data.txt.gz results                       # clean IBRL + inject (seed 42)
python scripts/run_sensitivity.py results/df_exp.pkl results/sensitivity_grid.csv   # Fig. 9 (27 runs)
python scripts/load_swat.py data/SWaT_Dataset_Normal_v1.xlsx data/SWaT_Dataset_Attack_v0.xlsx results/swat.npz
python scripts/run_swat.py results/swat.npz results/swat_check.json            # Table 12
python scripts/run_parity.py results/ibrl_clean.pkl results/swat.npz results/parity.json
python scripts/run_swat_parity_diagnosis.py results/swat.npz results/parity_swat_diagnosis.json   # Fig. 4b
python scripts/generate_all_figures.py --ibrl-raw data/data.txt.gz --results results --figs figs
```

`generate_all_figures.py` writes fig1–fig11 at 600 DPI with bold axis labels. fig1 is TikZ and needs `pdflatex`. `graphical_abstract.tex` compiles with `pdflatex`.

## 4. What was verified, and what was not

| Item | Status |
|---|---|
| Protocol A Core F1 0.7857, A-T 0.6802 and confusion counts | re-run, exact (scikit-learn 1.6.1) |
| SWaT Table 12 (all 18 values) | re-run, exact |
| IBRL Float32 parity 8.652e-4 | re-run, exact (first mote, no gate) |
| Protocol N (1,501 frames, 13 motes; raw 0.9556 vs 0.2132) and A-U core/raw/spatial | re-run, exact |
| Mote-level bootstrap CIs, Page-Hinkley, HST, IF, common-mode check | re-run, exact |
| Sensitivity grid (27 runs) | new; default cell = 0.7857 |
| Protocol B five seeds, back-ends, trust | re-run with the unchanged G1/G2 code; the paper reports the re-run values (raw RF identical to the old saved output; core/spatial/trust differ from the old saved output, which cannot be reproduced even with the library versions it recorded) |
| Rolling-window RF baseline (0.9389; unseen 0.9675 / 0.9826) | not exactly reproducible: pandas 3.1.2 gives 0.9385 / 0.9685 / 0.9836, pandas 2.2.3 gives 0.9426 / 0.9683 / 0.9836 (pandas rolling-std changes); paper keeps the saved values |
| ESP32 latency/heap | Wokwi simulation of a simplified sketch; no physical board |
| 17.6% alert rate in Fig. 11 | illustrative only; no measurement behind it |
| SWaT Float32 parity | **does not hold** (max 1.0; 31.4% of f^CA steps > 0.01); disclosed in Sec. 5.1 |
