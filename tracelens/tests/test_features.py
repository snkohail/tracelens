import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from code_features import detect_checks, code_features
from dialogue_features import parse_log, dialogue_features

PHP = """<?php
if (empty($_POST['budget']) || !isset($_POST['checkin'])) { echo 'missing'; }
$budget = floatval($_POST['budget']); $checkin = strtotime($_POST['checkin']); $checkout = strtotime($_POST['checkout']);
$today = strtotime(date('Y-m-d'));
if ($checkin < $today) { echo 'past'; }
if ($checkout <= $checkin) { echo 'order'; }
$nights = ($checkout - $checkin) / (60 * 60 * 24);
$rates = ['standard' => 100, 'deluxe' => 150, 'suite' => 200];
$total = $nights * $rates[$_POST['room']];
if ($total > $budget) { echo htmlspecialchars('over budget'); }
?>"""


def test_all_checks_detected():
    f = detect_checks(PHP, "")
    assert all(v == 1 for v in f.values()), f


def test_arrow_is_not_a_comparison():
    f = detect_checks("<?php $d = (new DateTime($in))->diff(new DateTime($out)); ?>", "")
    assert f["feat_checkin_before_checkout"] == 0 and f["feat_nights_calc"] == 1


def test_output_empty_is_not_input_validation():
    assert detect_checks("<?php if (!empty($message)) echo $message; ?>", "")["feat_empty_isset"] == 0


def test_server_score_weights():
    assert code_features(PHP, "")["server_score"] == 24


def test_parse_chatgpt_export():
    s, a, fmt = parse_log("Skip to content\nYou said:\nwrite me php\nChatGPT said:\nSure, here it is\nYou said:\nwhy strtotime?\nChatGPT said:\nBecause")
    assert fmt == "chatgpt_export" and s == ["write me php", "why strtotime?"] and len(a) == 2


def test_parse_marker_transcript_and_custom_gpt():
    s, a, _ = parse_log("Student (Turn 1)\nhello\nChatGPT (Turn 1)\nhi\nStudent (Turn 2)\nfix it\nHtml & PHP said:\ndone")
    assert s == ["hello", "fix it"] and a == ["hi", "done"]


def test_assistant_text_never_enters_features():
    s, a, _ = parse_log("You said:\nhello\nChatGPT said:\ntest test debug error verify edge case")
    assert dialogue_features(s)["mentions_testing"] == 0


def test_parse_turns_order_and_whole_transcript_messages():
    from dialogue_features import parse_turns, whole_transcript_messages
    turns, fmt = parse_turns("You said:\nhello\nChatGPT said:\nhi there\nYou said:\nfix it\nChatGPT said:\ndone, now test it")
    assert fmt == "chatgpt_export" and [r for r, _ in turns] == ["s", "a", "s", "a"]
    msgs = whole_transcript_messages(turns)
    assert msgs == ["hello hi there", "fix it done, now test it"]
    assert dialogue_features(msgs)["mentions_testing"] == 1
    assert dialogue_features([t for r, t in turns if r == "s"])["mentions_testing"] == 0


def test_optional_outcome_paths():
    import numpy as np, pandas as pd
    from analysis import reduced_grade_analysis, prior_adjustment
    rng = np.random.default_rng(0); n = 30
    M = pd.DataFrame({"student": range(1, n + 1), "grade": rng.uniform(50, 100, n).round(), "total_features": rng.integers(0, 9, n),
                      "feat_budget_compare": rng.integers(0, 2, n), "cluster": ["validating"] * 24 + ["non-validating"] * 6})
    M["grade_validation"] = (M.grade * .3).round(); M["grade_process"] = (M.grade * .1).round(); M["prior_score"] = (M.grade + rng.normal(0, 10, n)).round()
    T, s = reduced_grade_analysis(M)
    assert list(T.outcome) == ["grade", "grade_reduced"] and s["n"] == n
    T2, _ = prior_adjustment(M)
    assert {"grade ~ cluster", "grade ~ cluster + prior"} <= set(T2.model)
    assert reduced_grade_analysis(M.drop(columns=["grade_validation"]))[0] is None
    assert prior_adjustment(M.drop(columns=["prior_score"]))[0] is None
