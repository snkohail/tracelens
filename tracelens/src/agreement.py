#!/usr/bin/env python3
"""Detectors vs the teaching assistant's manual coding (data/manual_audit.csv), with the code line behind every disagreement.
Usage: python src/agreement.py  -> results/main/tables/detector_vs_manual_agreement.csv and ..._evidence.csv"""
import os, re, sys
import pandas as pd
from sklearn.metrics import cohen_kappa_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from code_features import CHECKS
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = {"feat_empty_isset": r"\b(empty|isset)\s*\(", "feat_type_validation": r"\b(is_numeric|is_int|is_float|ctype_\w+|filter_var|intval|floatval)\s*\(|\(\s*(int|float)\s*\)\s*\$",
      "feat_sanitization": r"htmlspecialchars|strip_tags|trim\s*\(|filter_input|FILTER_SANITIZE", "feat_checkin_before_checkout": r"(<=|>=|<|>)\s*\(?\s*(strtotime|new|\$)|(night|day|diff)\w*\s*(<=|<|==)\s*[01]\b",
      "feat_past_date": r"today|\bnow\b|current|time\(\)|date\(\s*['\"]Y|min\s*=", "feat_nights_calc": r"diff|86400|60\s*\*\s*60|DateInterval",
      "feat_price_mapping": r"standard|deluxe|suite|value\s*=\s*['\"]?(100|150|200)", "feat_budget_compare": r"budget"}
auto = pd.read_csv(os.path.join(ROOT, "data", "processed", "students40.csv")).set_index("student")
man = pd.read_csv(os.path.join(ROOT, "data", "manual_audit.csv")).set_index("student")
ids = auto.index.intersection(man.index); rows, ev = [], []
for c in CHECKS:
    a, m = auto.loc[ids, c].astype(int), man.loc[ids, c].astype(int)
    rows.append({"check": c, "agreement": round((a == m).mean(), 3), "kappa": round(cohen_kappa_score(a, m), 3) if a.nunique() > 1 and m.nunique() > 1 else float("nan"),
                 "manual0_auto1": int(((m == 0) & (a == 1)).sum()), "manual1_auto0": int(((m == 1) & (a == 0)).sum())})
    for sid in ids[(a != m).values]:
        d = os.path.join(ROOT, "data", "raw", str(sid)); txt = "\n".join(open(os.path.join(d, f), encoding="utf-8", errors="replace").read() for f in sorted(os.listdir(d)) if f.lower().endswith((".php", ".html", ".htm")))
        hits = [l.strip()[:100] for l in txt.split("\n") if re.search(EV[c], l, re.I) and not l.strip().startswith(("//", "#", "<!--"))][:2]
        ev.append({"student": sid, "check": c, "manual": int(m[sid]), "auto": int(a[sid]), "evidence": " || ".join(hits) if hits else "(no keyword hit)"})
A = pd.DataFrame(rows); tot = (auto.loc[ids, CHECKS].astype(int).values == man.loc[ids, CHECKS].astype(int).values)
os.makedirs(os.path.join(ROOT, "results", "main", "tables"), exist_ok=True)
A.to_csv(os.path.join(ROOT, "results", "main", "tables", "detector_vs_manual_agreement.csv"), index=False); pd.DataFrame(ev).to_csv(os.path.join(ROOT, "results", "main", "tables", "detector_vs_manual_evidence.csv"), index=False)
print(A.to_string(index=False)); print(f"overall agreement over {tot.size} cells: {tot.mean():.3f} | overall kappa: {cohen_kappa_score(auto.loc[ids, CHECKS].astype(int).values.ravel(), man.loc[ids, CHECKS].astype(int).values.ravel()):.3f}")
E = pd.DataFrame(ev); print(f"disagreements: {len(E)} | manual0/auto1 with a matching code line: {int(((E.manual==0)&(E.auto==1)&(E.evidence!='(no keyword hit)')).sum())} | manual1/auto0: {int(((E.manual==1)&(E.auto==0)).sum())}")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120); print(E[(E.manual == 1) & (E.auto == 0)].to_string(index=False)); print(E[(E.manual == 0) & (E.auto == 1) & (E.student > 27)].to_string(index=False))
