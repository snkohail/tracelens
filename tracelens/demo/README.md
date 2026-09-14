<p><img src="assets/tracelens_lockup.png" height="44" alt="TraceLens"></p>

# TraceLens

Source-linked evidence from a student–ChatGPT conversation and the submitted code, for instructor review. TraceLens separates student and assistant turns, computes the dialogue indicators on the student's turns only, detects the validation checks in the code, and shows the turn or source line behind every value. It predicts no grade and assigns no student category.

## Run

```bash
pip install -r demo/requirements-demo.txt      # streamlit, pandas (+ the repository's src/)
streamlit run demo/app.py
```

Everything runs locally. Choose one of the two synthetic examples in the sidebar or upload a saved conversation (ChatGPT web export with `You said:` / `ChatGPT said:`, or a transcript with `Student:` / `ChatGPT:` markers) together with the `.php` / `.html` files.

## What it shows

| View | Content |
|---|---|
| Overview | student and assistant turns and words, the student's share of the words, checks found in the code |
| Conversation trace | student turns in full, assistant replies collapsed |
| Dialogue indicators | the 21 indicators of the study on the student's turns, each with the turns and matched expressions behind it |
| Code checks | the eight task-specific validation checks with the source lines that triggered them, plus size and structure |
| Student-only vs whole transcript | the same indicators recomputed on whole-transcript messages, extra matches coloured by origin (student or assistant) |
| Export | full analysis with evidence as JSON, feature vector as CSV |

<p align="center">
<img src="assets/screenshots/02_dialogue_indicators.png" width="49%" alt="Dialogue indicators"> <img src="assets/screenshots/03_code_checks.png" width="49%" alt="Code checks">
</p>
<p align="center"><img src="assets/screenshots/04_comparison.png" width="80%" alt="Student-only versus whole transcript"></p>

## How it relates to the study

The app imports the detectors (`src/code_features.py`) and the parser and dialogue patterns (`src/dialogue_features.py`) of the study unchanged. `tests/test_demo.py` verifies, when the study's raw submissions are available locally, that the values the tool displays for all 40 submissions equal those in `data/processed/students40.csv` and that every value is accounted for by its evidence; the synthetic examples are checked in every run.

The two examples in `examples/` were written for the demonstration and contain no student data: a thorough dialogue whose code implements all eight checks, and a minimal transcript whose code implements three.

## Adapting the code checks

The eight detectors are rules for the hotel-booking assignment. They live in the `RULES` table of `src/code_features.py` as regular expressions with a scope (`php` or `both`); replacing that table adapts the code-check view to another task. The dialogue indicators are task-independent.

## Files

```
app.py                 Streamlit interface
tracelens.py           analysis and evidence assembly on top of src/
examples/              two synthetic submissions (conversation.txt + code files)
assets/                logo and screenshots
requirements-demo.txt  extra dependencies for the app
```
