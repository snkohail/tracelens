"""The demo shows exactly what the pipeline computes, and every value is accounted for by its evidence."""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "demo"))
from tracelens import analyse, load_example, load_submission, list_examples, EXAMPLES_DIR, TURN_COUNT_FEATURES, MATCH_COUNT_FEATURES, CHECKS, ROOT

RAW = os.path.join(ROOT, "data", "raw")
TABLE = os.path.join(ROOT, "data", "processed", "students40.csv")


def test_evidence_matches_feature_values_on_all_logs():
    if not os.path.isdir(RAW):
        return
    M = pd.read_csv(TABLE).set_index("student")
    for sid in sorted(int(d) for d in os.listdir(RAW) if d.isdigit()):
        conv, code = load_example(sid); R = analyse(conv, code)
        for c in CHECKS:  # detector value equals the published table, and evidence exists iff detected
            assert R["code_features"][c] == int(M.loc[sid, c]), (sid, c)
            assert (len(R["code_evidence"][c]) > 0) == bool(R["code_features"][c]), (sid, c)
        if R["dialogue_features"] is None:
            assert M.loc[sid, "chat_available"] == 0
            continue
        for f in TURN_COUNT_FEATURES:
            assert len(R["dialogue_evidence"][f]) == R["dialogue_features"][f] == M.loc[sid, f], (sid, f)
        for f in MATCH_COUNT_FEATURES:
            assert sum(len(e[2]) for e in R["dialogue_evidence"][f]) == R["dialogue_features"][f] == M.loc[sid, f], (sid, f)


def test_whole_transcript_extra_matches_are_attributed_to_assistant_text():
    conv = "You said:\nplease write the php\nChatGPT said:\nSure. You should test it and debug any error.\nYou said:\nthanks\nChatGPT said:\nAn alternative is to verify with unit tests."
    R = analyse(conv, {"a.php": "<?php echo 1; ?>"})
    assert R["dialogue_features"]["mentions_testing"] == 0 and R["dialogue_features_whole_transcript"]["mentions_testing"] == 2
    assert R["assistant_side_matches"]["mentions_testing"] == 2 and R["assistant_side_matches"]["alternative_consideration"] == 1
    assert R["conversation"]["student_word_share"] < 0.5


def test_synthetic_examples_are_parsed_and_diverse():
    ex = {d: analyse(*load_submission(os.path.join(EXAMPLES_DIR, d))) for d in list_examples()}
    a, b = ex["thorough_dialogue_full_validation"], ex["minimal_dialogue_partial_validation"]
    assert a["conversation"]["format"] == "chatgpt_export" and b["conversation"]["format"] == "student_chatgpt_markers"
    assert a["code_features"]["total_features"] == 8 and b["code_features"]["total_features"] == 3
    assert a["dialogue_features"]["validation_seeking"] >= 1 and a["dialogue_features"]["mentions_testing"] >= 1 and b["dialogue_features"]["mentions_testing"] == 0
    assert b["dialogue_features_whole_transcript"]["mentions_testing"] > 0  # contamination visible on the minimal example
    for R in ex.values():
        for c in CHECKS:
            assert (len(R["code_evidence"][c]) > 0) == bool(R["code_features"][c])
