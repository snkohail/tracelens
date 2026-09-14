# Codebook: `data/processed/students40.csv`

One row per student (n = 40), anonymised as `student` 1–40. Built by `src/build_dataset.py` from `data/raw/<student>/` (the submitted PHP/HTML files and the saved ChatGPT conversation) and `data/grades_labels.csv`.

| column | type | definition |
|---|---|---|
| `student` | int | anonymous identifier |
| `php_files`, `html_files` | int | number of submitted PHP and HTML files |
| `feat_empty_isset` | 0/1 | `empty()` or `isset()` applied to a submitted field (PHP) |
| `feat_type_validation` | 0/1 | numeric or type check, or cast, of a submitted value (`is_numeric`, `filter_var`, `intval`, `(int)`, ...) |
| `feat_sanitization` | 0/1 | `htmlspecialchars`, `trim`, `strip_tags`, `filter_input`, ... on input or output |
| `feat_checkin_before_checkout` | 0/1 | explicit comparison of the two dates, or a guard on nights/days <= 0 |
| `feat_past_date` | 0/1 | comparison of a date with the current date on the server, or a `min` attribute set from the server date |
| `feat_nights_calc` | 0/1 | date difference converted to nights (`->diff`, `date_diff`, division by 86400, ...) |
| `feat_price_mapping` | 0/1 | room type mapped to a nightly rate in PHP, or numeric option values (100/150/200) in the form |
| `feat_budget_compare` | 0/1 | total cost compared with the submitted budget |
| `server_score` | 0–24 | weighted sum of the checks (3,3,3,4,3,2,3,3), the weighting of the original manual audit |
| `total_features` | 0–8 | number of checks implemented (validation coverage) |
| `grade` | 0–100 | instructor's rubric grade for the exam submission (`data/grades_labels.csv`) |
| `instructor_label` | SA/FI/SI | instructor's holistic classification made during grading (Shallow Adopter, Functional Implementer, Strategic Implementer); descriptive only |
| `loc` | int | non-blank, non-comment lines over all submitted PHP and HTML files |
| `code_structure` | 1–4 | 1 basic; 2 one function or more than 30 lines; 3 several functions; 4 class-based |
| `chat_available` | 0/1 | a conversation with at least one parseable student turn |
| `log_format` | text | `chatgpt_export` (web export, "You said:"), `student_chatgpt_markers` (transcript with Student/ChatGPT markers), `no_markers` (not parseable), `no_log` |
| `student_turns` | int | number of student turns parsed |
| `conv_depth` | count | number of student turns |
| `refinements` | count | student turns asking to update/adjust/fix/change/add/remove/modify/improve/refactor |
| `conceptual_qs` | count | student turns containing why/how/what if/explain/concept/principle |
| `code_requests` | count | student turns containing write/provide/give me/generate/create/show me/code/implement |
| `deep_q_ratio` | ratio | deep questions (why/how does/what if/explain/...) over turns containing a question mark |
| `self_explain_per100`, `comparative_per100`, `metacog_per100` | rate | matches of the self-explanation, comparative and metacognitive patterns per 100 student words |
| `error_repair_chain_count` | count | student turns mentioning error/wrong/fix/debug/issue/problem |
| `ai_challenge_rate` | ratio | share of student turns that challenge the assistant (why did you/justify/that's wrong/incorrect/disagree/...) |
| `validation_seeking` | count | turns asking whether something is correct/works, or to validate/verify/review |
| `mentions_testing` | count | turns mentioning test/testing/edge case/verify/debug/error |
| `synthesis_integration` | count | turns with combine/integrate/merge/building on/... |
| `discusses_requirements` | count | turns mentioning requirement/spec/rubric/criteria/... |
| `causal_reasoning`, `evaluation_judgment` | count | matches of causal and evaluative patterns in all student text |
| `uses_conditional_thinking`, `problem_decomposition`, `alternative_consideration`, `edge_case_thinking` | count | turns containing the respective keyword sets |
| `ct_patterns_per_100_words` | rate | sum of the eight critical-thinking indicators per 100 student words |

Dialogue columns are empty for the one student whose saved conversation has no recognisable turn markers.
All dialogue features are computed on the student's own turns; assistant text never enters a feature.
Pattern definitions are in `src/dialogue_features.py`; detector definitions in `src/code_features.py`.

## Optional columns of `data/grades_labels.csv`

Any further column of `data/grades_labels.csv` is passed through to `students40.csv` unchanged. `src/analysis.py` recognises `grade_validation` and `grade_process` (rubric components in points) and `prior_score` (earlier course achievement); see README.

## `data/processed/dialogue_whole40.csv` (ablation only)

One row per student: `chat_available`, `student_turns`, `assistant_turns`, `student_words`, `assistant_words`, and the same 21 dialogue features computed on whole-transcript messages, each student turn joined with the assistant replies that follow it (the way the original pipeline formed messages). Assistant text before the first student turn is dropped. These values are used only for the contamination ablation and never as features of the main analysis.
