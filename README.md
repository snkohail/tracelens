<p><img src="demo/assets/tracelens_lockup.png" height="44" alt="TraceLens"></p>

# TraceLens and the AI-assisted programming exam study

Code and data for a study of 40 submissions to a PHP hotel-booking midterm in which students were allowed to use ChatGPT, and **TraceLens**, an instructor-facing tool that runs the same analysis on a single submission and shows the evidence behind every value. The accompanying manuscript is under review and is not part of this repository.

<p align="center"><img src="demo/assets/screenshots/01_overview.png" width="720" alt="TraceLens overview"></p>

## Repository layout

| Folder | Contents |
|---|---|
| `data/` | processed table (`processed/students40.csv`, see `CODEBOOK.md`), grades and instructor labels, the teaching assistant's manual coding of the eight checks |
| `src/` | detectors for the eight validation checks, conversation parser and dialogue features, dataset builder, analyses, detector-vs-manual agreement |
| `results/` | tables, figures and `summary.json` for the main analysis and the sensitivity analysis |
| `demo/` | TraceLens Streamlit app with two synthetic examples ([demo/README.md](demo/README.md)) |
| `tests/` | pytest suite: detectors, parser, and demo-equals-dataset checks |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_all.sh                      # results -> tests
```

```bash
pip install -r demo/requirements-demo.txt
streamlit run demo/app.py         # TraceLens
```

Results are deterministic (fixed seeds). `src/analysis.py --exclude 1,17,21,25,28,29` produces the sensitivity analysis; two optional analyses run automatically when `data/grades_labels.csv` carries rubric component scores (`grade_validation`, `grade_process`) or a `prior_score` column.

## Main findings

- Students implemented a median of 5 of 8 validation checks; past-date rejection was rare (17.5%).
- Two data-driven clusters, validating (n = 34) and non-validating (n = 6), differ by 15 grade points (d = 1.10); the split is unchanged without the derived variables, and it does not recover the instructor's three-category classification (ARI = −0.06).
- No code or dialogue feature predicts the grade out of sample; no correlation survives Holm correction.
- Students wrote a median of 17% of the words in their ChatGPT logs. Dialogue features recomputed on whole transcripts change substantially but are not related to the grade either.

## Data

The processed table, the grades and labels and the manual coding are included, and every analysis runs from them. The students' own code and conversations are not distributed; `src/build_dataset.py` and `src/agreement.py` need them and are skipped by `run_all.sh` when `data/raw/` is absent. Grades were assigned before any of these analyses. The demo ships only synthetic examples.

## License

MIT, see `LICENSE`.
