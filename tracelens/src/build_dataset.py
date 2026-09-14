#!/usr/bin/env python3
"""Build data/processed/students40.csv (and dialogue_whole40.csv for the ablation) from data/raw/ and data/grades_labels.csv.
Extra columns of grades_labels.csv are passed through unchanged.

Usage: python src/build_dataset.py [--raw data/raw] [--out data/processed/students40.csv]
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from code_features import code_features, CHECKS
from dialogue_features import parse_turns, dialogue_features, whole_transcript_messages, word_count, FEATURES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLS = (["student", "php_files", "html_files"] + CHECKS + ["server_score", "total_features", "grade", "instructor_label", "loc",
        "code_structure", "chat_available", "log_format", "student_turns"] + FEATURES)
WHOLE_COLS = ["student", "chat_available", "student_turns", "assistant_turns", "student_words", "assistant_words"] + FEATURES


def read(p):
    with open(p, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def build(raw_dir, meta_path):
    meta = pd.read_csv(meta_path).set_index("student")
    extra = [c for c in meta.columns if c not in ("grade", "instructor_label")]
    rows, whole = [], []
    for sid in sorted(int(d) for d in os.listdir(raw_dir) if d.isdigit()):
        d = os.path.join(raw_dir, str(sid))
        files = sorted(f for f in os.listdir(d) if not f.startswith(".") and os.path.isfile(os.path.join(d, f)))
        phpf = [f for f in files if f.lower().endswith(".php")]
        htmlf = [f for f in files if f.lower().endswith((".html", ".htm"))]
        php = "\n".join(read(os.path.join(d, f)) for f in phpf); html = "\n".join(read(os.path.join(d, f)) for f in htmlf)
        cf = code_features(php, html)
        logf = next((f for f in (str(sid), str(sid) + ".txt") if f in files), None)
        turns, fmt = parse_turns(read(os.path.join(d, logf))) if logf else ([], "no_log")
        s_turns = [t for r, t in turns if r == "s"]; a_turns = [t for r, t in turns if r == "a"]
        r = {"student": sid, "php_files": len(phpf), "html_files": len(htmlf), **cf,
             "grade": meta.loc[sid, "grade"] if sid in meta.index else np.nan,
             "instructor_label": meta.loc[sid, "instructor_label"] if sid in meta.index else "",
             "chat_available": int(bool(s_turns)), "log_format": fmt, "student_turns": len(s_turns)}
        r.update(dialogue_features(s_turns) if s_turns else {k: np.nan for k in FEATURES})
        for c in extra:
            r[c] = meta.loc[sid, c] if sid in meta.index else np.nan
        rows.append(r)
        w = {"student": sid, "chat_available": int(bool(s_turns)), "student_turns": len(s_turns), "assistant_turns": len(a_turns),
             "student_words": word_count(s_turns), "assistant_words": word_count(a_turns)}
        w.update(dialogue_features(whole_transcript_messages(turns)) if s_turns else {k: np.nan for k in FEATURES})
        whole.append(w)
    return pd.DataFrame(rows)[COLS + extra], pd.DataFrame(whole)[WHOLE_COLS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", default=os.path.join(ROOT, "data", "raw"))
    ap.add_argument("--meta", default=os.path.join(ROOT, "data", "grades_labels.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "processed", "students40.csv"))
    ap.add_argument("--out-whole", default=os.path.join(ROOT, "data", "processed", "dialogue_whole40.csv"))
    a = ap.parse_args(); df, wf = build(a.raw, a.meta)
    df.to_csv(a.out, index=False, float_format="%.6g"); wf.to_csv(a.out_whole, index=False, float_format="%.6g")
    print(f"wrote {a.out}: {df.shape[0]} students x {df.shape[1]} columns; {a.out_whole}: {wf.shape[0]} x {wf.shape[1]}")
