"""TraceLens core: source-linked evidence from a conversation and the submitted code, using the study's own modules (src/)."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from code_features import CHECKS, LABELS as CHECK_LABELS, WEIGHTS, code_features, check_evidence  # noqa: E402
from dialogue_features import (FEATURES, LABELS as FEATURE_LABELS, parse_turns, whole_transcript_messages,  # noqa: E402
                               dialogue_features, dialogue_evidence, word_count)

TURN_COUNT_FEATURES = ["conv_depth", "refinements", "conceptual_qs", "code_requests", "error_repair_chain_count", "validation_seeking",
                       "mentions_testing", "synthesis_integration", "discusses_requirements", "uses_conditional_thinking",
                       "problem_decomposition", "alternative_consideration", "edge_case_thinking"]
MATCH_COUNT_FEATURES = ["causal_reasoning", "evaluation_judgment"]
RATE_FEATURES = ["deep_q_ratio", "self_explain_per100", "comparative_per100", "metacog_per100", "ai_challenge_rate", "ct_patterns_per_100_words"]
GROUPS = {"Interaction": ["conv_depth", "refinements", "conceptual_qs", "code_requests", "deep_q_ratio", "error_repair_chain_count", "ai_challenge_rate"],
          "Verification and requirements": ["validation_seeking", "mentions_testing", "synthesis_integration", "discusses_requirements"],
          "Critical-thinking indicators": ["self_explain_per100", "comparative_per100", "metacog_per100", "causal_reasoning", "evaluation_judgment",
                                           "uses_conditional_thinking", "problem_decomposition", "alternative_consideration", "edge_case_thinking",
                                           "ct_patterns_per_100_words"]}


def read_text(data) -> str:
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def split_code_files(files: dict) -> tuple:
    """files: {name: text}. Returns (php_text, html_text) in the order build_dataset.py uses (sorted by name)."""
    php = "\n".join(files[n] for n in sorted(files) if n.lower().endswith(".php"))
    html = "\n".join(files[n] for n in sorted(files) if n.lower().endswith((".html", ".htm")))
    return php, html


def merged_with_boundaries(turns):
    """Whole-transcript messages with the length of their student part."""
    msgs, bounds = [], []
    for role, t in turns:
        if role == "s":
            msgs.append(t); bounds.append(len(t))
        elif msgs:
            msgs[-1] = msgs[-1] + " " + t
    assert msgs == whole_transcript_messages(turns)
    return list(zip(msgs, bounds))


def assistant_side_matches(turns) -> dict:
    """Per feature, how many whole-transcript evidence entries exist only because of assistant text."""
    pairs = merged_with_boundaries(turns)
    whole = dialogue_evidence([m for m, _ in pairs]); student_only = dialogue_evidence([m[:b] for m, b in pairs])
    out = {}
    for f in FEATURES:
        if f in TURN_COUNT_FEATURES:
            out[f] = len(whole[f]) - len(student_only[f])
        elif f in MATCH_COUNT_FEATURES + ["self_explain_per100", "comparative_per100", "metacog_per100"]:
            out[f] = sum(len(e[2]) for e in whole[f]) - sum(len(e[2]) for e in student_only[f])
        else:
            out[f] = None
    return out


def analyse(conversation_text: str, code_files: dict) -> dict:
    """Full TraceLens analysis of one submission. Returns a JSON-serialisable dict."""
    turns, fmt = parse_turns(conversation_text) if conversation_text else ([], "no_log")
    s_turns = [t for r, t in turns if r == "s"]; a_turns = [t for r, t in turns if r == "a"]
    php, html = split_code_files(code_files)
    cf = code_features(php, html) if code_files else None
    feats = dialogue_features(s_turns) if s_turns else None
    whole_msgs = whole_transcript_messages(turns) if s_turns else []
    feats_whole = dialogue_features(whole_msgs) if whole_msgs else None
    sw, aw = word_count(s_turns), word_count(a_turns)
    return {
        "conversation": {"format": fmt, "turns": [{"role": "student" if r == "s" else "assistant", "text": t} for r, t in turns],
                         "student_turns": len(s_turns), "assistant_turns": len(a_turns), "student_words": sw, "assistant_words": aw,
                         "student_word_share": (sw / (sw + aw)) if (sw + aw) else None},
        "dialogue_features": feats, "dialogue_evidence": dialogue_evidence(s_turns) if s_turns else None,
        "dialogue_features_whole_transcript": feats_whole, "assistant_side_matches": assistant_side_matches(turns) if s_turns else None,
        "code_files": sorted(code_files), "code_features": cf, "code_evidence": check_evidence(php, html) if code_files else None,
    }


EXAMPLES_DIR = os.path.join(ROOT, "demo", "examples")
EXAMPLE_TITLES = {"thorough_dialogue_full_validation": "Thorough dialogue, full validation (ChatGPT export)",
                  "minimal_dialogue_partial_validation": "Minimal dialogue, partial validation (pasted transcript)"}


def load_submission(folder: str, conversation_names=("conversation.txt",)) -> tuple:
    """(conversation_text, {filename: text}) from a folder holding the code files and one conversation file."""
    files = sorted(f for f in os.listdir(folder) if not f.startswith(".") and os.path.isfile(os.path.join(folder, f)))
    rd = lambda f: open(os.path.join(folder, f), encoding="utf-8", errors="replace").read()
    code = {f: rd(f) for f in files if f.lower().endswith((".php", ".html", ".htm"))}
    logf = next((f for f in conversation_names if f in files), None)
    return (rd(logf) if logf else ""), code


def list_examples():
    """Synthetic example submissions shipped with the demo (no student data)."""
    if not os.path.isdir(EXAMPLES_DIR):
        return []
    found = [d for d in os.listdir(EXAMPLES_DIR) if os.path.isdir(os.path.join(EXAMPLES_DIR, d))]
    return [d for d in EXAMPLE_TITLES if d in found] + sorted(d for d in found if d not in EXAMPLE_TITLES)


def load_example(student: int, raw_dir: str = os.path.join(ROOT, "data", "raw")) -> tuple:
    """(conversation_text, {filename: text}) for one anonymised submission of the study (private data; used by the tests only)."""
    return load_submission(os.path.join(raw_dir, str(student)), (str(student), str(student) + ".txt"))


def to_json(result: dict) -> str:
    return json.dumps(result, indent=1, ensure_ascii=False, default=float)


def attributed_matches(turns, feature: str):
    """Whole-transcript evidence for one feature, each match labelled 'student' or 'assistant' by its position."""
    out = []
    pairs = merged_with_boundaries(turns); ev = dialogue_evidence([m for m, _ in pairs])[feature]
    for i, m, matches in ev:
        b = pairs[i][1]; low = m.lower()
        labelled = [(x, "assistant" if low.find(x.lower()) >= b else "student") for x in matches]
        out.append((i, m, b, labelled))
    return out
