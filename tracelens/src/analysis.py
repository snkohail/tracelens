#!/usr/bin/env python3
"""All analyses reported in the paper; the instructor grade is the only outcome.

Usage: python src/analysis.py [--data ...] [--whole ...] [--out results/main] [--exclude 1,17,21]
Optional analyses run when data/grades_labels.csv has grade_validation and grade_process (reduced grade) or prior_score.
"""
import argparse, json, os, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict, permutation_test_score, KFold
from sklearn.pipeline import make_pipeline
from statsmodels.stats.multitest import multipletests
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from code_features import CHECKS
from dialogue_features import FEATURES as DIALOGUE
warnings.filterwarnings("ignore"); SEED = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = CHECKS + ["server_score", "loc", "code_structure"]
LABEL = {"feat_empty_isset": "Empty-field check", "feat_type_validation": "Type validation", "feat_sanitization": "Input sanitisation",
         "feat_checkin_before_checkout": "Check-in before check-out", "feat_past_date": "Past-date rejection", "feat_nights_calc": "Nights calculation",
         "feat_price_mapping": "Room-price mapping", "feat_budget_compare": "Budget comparison", "server_score": "Weighted server score",
         "total_features": "Validation coverage (0-8)", "loc": "Lines of code", "code_structure": "Code structure (1-4)"}
RF = lambda: RandomForestRegressor(300, random_state=SEED, min_samples_leaf=2)


def loo(X, y, model):
    pred = cross_val_predict(make_pipeline(StandardScaler(), model), X, y, cv=LeaveOneOut())
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum(), float(np.abs(y - pred).mean())


def perm_p(X, y):
    return permutation_test_score(make_pipeline(StandardScaler(), Ridge(alpha=10.0)), X, y, cv=KFold(5, shuffle=True, random_state=SEED),
                                  n_permutations=500, scoring="r2", random_state=SEED)[2]


def corr_table(df, cols, outcome="grade"):
    rows = []
    for c in cols:
        x = df[c].astype(float).values
        if np.nanstd(x) == 0: continue
        r, p = stats.spearmanr(x, df[outcome].values, nan_policy="omit"); rows.append((c, LABEL.get(c, c), r, p))
    R = pd.DataFrame(rows, columns=["feature", "label", "rho", "p"]); R["p_holm"] = multipletests(R.p, method="holm")[1]
    return R.sort_values("rho", ascending=False)


def two_group(a, b):
    """Mann-Whitney p and Cohen's d (pooled SD) for two grade samples."""
    if len(a) < 2 or len(b) < 2: return np.nan, np.nan, np.nan
    U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return float(U), p, (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)


def cluster_robustness(M, ref):
    """k-means on alternative code feature sets: the derived server score removed, the eight checks alone, and a set without
    any single check. Compares each k=2 solution with the paper's (ref = labels on all code features)."""
    ref_low = set(M.student[ref == M.assign(l=ref).groupby("l")["total_features"].mean().idxmin()])
    rows = []
    for name, cols in [("all code features (paper)", CODE), ("without the weighted server score", CHECKS + ["loc", "code_structure"]),
                       ("eight checks only", CHECKS), ("coverage, size and structure only", ["total_features", "loc", "code_structure"])]:
        X = StandardScaler().fit_transform(M[cols].values.astype(float))
        sil = {k: silhouette_score(X, KMeans(k, n_init=50, random_state=SEED).fit_predict(X)) for k in (2, 3, 4)}
        l2 = KMeans(2, n_init=50, random_state=SEED).fit_predict(X); low = M.assign(l=l2).groupby("l")["total_features"].mean().idxmin()
        members = set(M.student[l2 == low]); g = M[M.grade.notna()].assign(l=l2[M.grade.notna().values])
        a, b = g[g.l != low].grade, g[g.l == low].grade; _, p, d = two_group(a, b)
        rows.append({"feature_set": name, "n_features": len(cols), "silhouette_k2": round(sil[2], 3), "silhouette_k3": round(sil[3], 3), "silhouette_k4": round(sil[4], 3),
                     "best_k": max(sil, key=sil.get), "sizes_k2": f"{len(M) - len(members)}/{len(members)}", "ari_vs_paper_k2": round(adjusted_rand_score(ref, l2), 3),
                     "low_coverage_cluster": " ".join(map(str, sorted(members))), "overlap_with_paper": f"{len(members & ref_low)}/{len(ref_low)}",
                     "grade_gap_k2": round(a.mean() - b.mean(), 1), "cohen_d_k2": round(d, 2), "mann_whitney_p_k2": round(p, 3)})
    return pd.DataFrame(rows)


def reduced_grade_analysis(M):
    """Cluster comparison and coverage correlation on a grade that excludes the rubric components overlapping the features
    (validation and error handling, 30 points; process evidence from the conversation, 10 points), rescaled to 0-100.
    Needs grade_validation and grade_process (from data/grades_labels.csv) and the k=2 cluster names. Returns (table, summary) or (None, None)."""
    if not {"grade_validation", "grade_process", "cluster"}.issubset(M.columns): return None, None
    R = M[M.grade.notna() & M.grade_validation.notna() & M.grade_process.notna()].copy()
    if len(R) < 10 or not {"validating", "non-validating"} <= set(R.cluster): return None, None
    R["grade_reduced"] = (R.grade - R.grade_validation - R.grade_process) * 100.0 / 60.0
    rows = []
    for outcome in ("grade", "grade_reduced"):
        a, b = R[R.cluster == "validating"][outcome], R[R.cluster == "non-validating"][outcome]; U, p, d = two_group(a, b)
        rc, pc = stats.spearmanr(R.total_features, R[outcome]); rb, pb = stats.spearmanr(R.feat_budget_compare, R[outcome])
        rows.append({"outcome": outcome, "n": len(R), "validating_mean": round(a.mean(), 1), "non_validating_mean": round(b.mean(), 1), "gap": round(a.mean() - b.mean(), 1),
                     "cohen_d": round(d, 2), "mann_whitney_p": round(p, 4), "rho_coverage": round(rc, 3), "p_coverage": round(pc, 3), "rho_budget_compare": round(rb, 3), "p_budget_compare": round(pb, 3)})
    T = pd.DataFrame(rows); return T, {"n": len(R), "rows": T.to_dict("records")}


def prior_adjustment(M):
    """OLS of the grade on cluster membership with and without prior achievement (prior_score from data/grades_labels.csv), and the
    coverage-grade Spearman correlation partialled for prior achievement (rank residuals). Returns (table, summary) or (None, None)."""
    if not {"prior_score", "cluster"}.issubset(M.columns): return None, None
    P = M[M.grade.notna() & M.prior_score.notna()].copy()
    if len(P) < 10 or not {"validating", "non-validating"} <= set(P.cluster): return None, None
    import statsmodels.formula.api as smf
    P["nonvalidating"] = (P.cluster == "non-validating").astype(int); rows = []
    for name, f in [("grade ~ cluster", "grade ~ nonvalidating"), ("grade ~ cluster + prior", "grade ~ nonvalidating + prior_score"), ("grade ~ prior", "grade ~ prior_score")]:
        m = smf.ols(f, P).fit(); ci = m.conf_int()
        for term in [t for t in m.params.index if t != "Intercept"]:
            rows.append({"model": name, "n": len(P), "term": term, "coef": round(m.params[term], 2), "ci_low": round(ci.loc[term, 0], 2), "ci_high": round(ci.loc[term, 1], 2), "p": round(m.pvalues[term], 4), "r2": round(m.rsquared, 3)})
    rp, pp = stats.spearmanr(P.prior_score, P.grade); rk = P[["total_features", "grade", "prior_score"]].rank()
    resid = lambda y, x: y - np.polyval(np.polyfit(x, y, 1), x)
    rpar, ppar = stats.pearsonr(resid(rk.total_features.values, rk.prior_score.values), resid(rk.grade.values, rk.prior_score.values))
    rows.append({"model": "spearman prior vs grade", "n": len(P), "term": "prior_score", "coef": round(rp, 3), "ci_low": np.nan, "ci_high": np.nan, "p": round(pp, 4), "r2": np.nan})
    rows.append({"model": "partial spearman coverage vs grade given prior", "n": len(P), "term": "total_features", "coef": round(rpar, 3), "ci_low": np.nan, "ci_high": np.nan, "p": round(ppar, 4), "r2": np.nan})
    T = pd.DataFrame(rows); return T, T.to_dict("records")


def main(data, whole, out, exclude):
    os.makedirs(os.path.join(out, "tables"), exist_ok=True); os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    M = pd.read_csv(data); M["instructor_label"] = M.instructor_label.fillna("")
    if exclude: M = M[~M.student.isin(exclude)].copy()
    G = M[M.grade.notna()].copy(); C = M[M.chat_available == 1].copy(); GC = G[G.chat_available == 1].copy(); S = {}
    S["n"], S["n_grade"], S["n_log"], S["n_both"] = len(M), len(G), len(C), len(GC); rng = np.random.default_rng(SEED)
    # 1 descriptives
    prev = pd.DataFrame({"check": [LABEL[c] for c in CHECKS], "students_implementing": M[CHECKS].sum().values, "percent": (M[CHECKS].mean().values * 100).round(1)})
    prev.to_csv(os.path.join(out, "tables", "check_prevalence.csv"), index=False)
    S["coverage"] = {"mean": round(M.total_features.mean(), 2), "sd": round(M.total_features.std(), 2), "median": float(M.total_features.median()), "distribution": {int(k): int(v) for k, v in M.total_features.value_counts().sort_index().items()}}
    S["grade"] = {"mean": round(G.grade.mean(), 1), "sd": round(G.grade.std(), 1), "median": float(G.grade.median()), "min": float(G.grade.min()), "max": float(G.grade.max())}
    S["loc"] = {"mean": round(M["loc"].mean(), 1), "sd": round(M["loc"].std(), 1)}; S["no_php"] = int((M.php_files == 0).sum()); S["log_formats"] = M.log_format.value_counts().to_dict()
    dd = C[DIALOGUE].describe(percentiles=[.25, .5, .75]).T[["50%", "25%", "75%", "max"]]; dd["zero_share"] = (C[DIALOGUE] == 0).mean().round(2).values
    dd.rename(columns={"50%": "median", "25%": "q1", "75%": "q3"}).round(2).to_csv(os.path.join(out, "tables", "dialogue_descriptives.csv"))
    S["turns"] = {"median": float(C.student_turns.median()), "q1": float(C.student_turns.quantile(.25)), "q3": float(C.student_turns.quantile(.75)), "max": int(C.student_turns.max())}
    lab = G[G.instructor_label != ""].groupby("instructor_label")["grade"].agg(["count", "mean", "std"]).round(1); lab.to_csv(os.path.join(out, "tables", "instructor_labels_descriptive.csv")); S["labels"] = lab.to_dict("index")
    # 2 associations with grade
    Rc = corr_table(G, CODE + ["total_features"]); Rc.round(3).to_csv(os.path.join(out, "tables", "corr_code_grade.csv"), index=False)
    bs = [stats.spearmanr(G.total_features.values[i], G.grade.values[i])[0] for i in (rng.integers(0, len(G), len(G)) for _ in range(2000))]
    r, p = stats.spearmanr(G.total_features, G.grade); S["coverage_vs_grade"] = {"rho": round(r, 3), "p": round(p, 3), "ci95": [round(np.nanpercentile(bs, 2.5), 2), round(np.nanpercentile(bs, 97.5), 2)]}
    S["code_top"] = Rc.head(3)[["label", "rho", "p", "p_holm"]].round(3).to_dict("records"); S["code_any_holm_sig"] = bool((Rc.p_holm < .05).any())
    Rd = corr_table(GC, DIALOGUE); Rd.round(3).to_csv(os.path.join(out, "tables", "corr_dialogue_grade.csv"), index=False)
    S["dialogue_top"] = Rd.head(3)[["feature", "rho", "p", "p_holm"]].round(3).to_dict("records"); S["dialogue_any_holm_sig"] = bool((Rd.p_holm < .05).any())
    # 2b contamination ablation: the same features on whole-transcript messages (student turn + following assistant replies)
    D = None
    if whole and os.path.exists(whole):
        W = pd.read_csv(whole); D = GC.merge(W[["student", "assistant_turns", "student_words", "assistant_words"] + DIALOGUE], on="student", suffixes=("", "_whole"))
        rows = []
        for c in DIALOGUE:
            xs, xw = D[c].astype(float), D[c + "_whole"].astype(float)
            rs, ps = stats.spearmanr(xs, D.grade) if xs.std() > 0 else (np.nan, np.nan); rw, pw = stats.spearmanr(xw, D.grade) if xw.std() > 0 else (np.nan, np.nan)
            rows.append({"feature": c, "median_student_only": round(xs.median(), 2), "median_whole": round(xw.median(), 2), "rho_student_only": rs, "p_student_only": ps, "rho_whole": rw, "p_whole": pw})
        AB = pd.DataFrame(rows); AB["p_holm_student_only"] = multipletests(AB.p_student_only.fillna(1), method="holm")[1]; AB["p_holm_whole"] = multipletests(AB.p_whole.fillna(1), method="holm")[1]
        AB.round(3).to_csv(os.path.join(out, "tables", "dialogue_ablation.csv"), index=False)
        share = D.student_words / (D.student_words + D.assistant_words)
        S["ablation"] = {"n": len(D), "student_word_share": {"median": round(share.median(), 3), "q1": round(share.quantile(.25), 3), "q3": round(share.quantile(.75), 3), "min": round(share.min(), 3), "max": round(share.max(), 3)},
                         "assistant_turns_median": float(D.assistant_turns.median()), "n_p05_student_only": int((AB.p_student_only < .05).sum()), "n_p05_whole": int((AB.p_whole < .05).sum()),
                         "n_holm_sig_student_only": int((AB.p_holm_student_only < .05).sum()), "n_holm_sig_whole": int((AB.p_holm_whole < .05).sum()),
                         "whole_top": AB.sort_values("rho_whole", ascending=False).head(3)[["feature", "rho_whole", "p_whole", "p_holm_whole"]].round(3).to_dict("records"),
                         "spearman_student_vs_whole_values": {c: round(stats.spearmanr(D[c], D[c + "_whole"])[0], 2) for c in DIALOGUE if D[c].std() > 0 and D[c + "_whole"].std() > 0}}
    # 3 grade prediction
    rows = []
    fams = [("code", CODE, G), ("coverage only", ["total_features"], G), ("dialogue", DIALOGUE, GC), ("code + dialogue", CODE + DIALOGUE, GC)]
    if D is not None: fams.append(("dialogue, whole transcript", [c + "_whole" for c in DIALOGUE], D))
    for fam, cols, df in fams:
        X = df[cols].fillna(0).values.astype(float); y = df.grade.values.astype(float)
        r2r, mr = loo(X, y, Ridge(alpha=10.0)); r2f, mf = loo(X, y, RF())
        pp = perm_p(X, y) if fam in ("code", "dialogue", "dialogue, whole transcript") and len(df) >= 15 else np.nan
        rows.append({"family": fam, "n": len(df), "n_features": len(cols), "ridge_loo_r2": round(r2r, 3), "ridge_mae": round(mr, 1), "rf_loo_r2": round(r2f, 3), "rf_mae": round(mf, 1), "permutation_p_ridge": round(pp, 3) if pp == pp else ""})
    P = pd.DataFrame(rows); P.to_csv(os.path.join(out, "tables", "grade_prediction_loo.csv"), index=False); S["prediction"] = P.to_dict("records")
    # 4 unsupervised structure on code features (grade never used)
    X = StandardScaler().fit_transform(M[CODE].values.astype(float)); ks = []
    for k in (2, 3, 4):
        l = KMeans(k, n_init=50, random_state=SEED).fit_predict(X); has = M.instructor_label != ""
        ks.append({"k": k, "silhouette": round(silhouette_score(X, l), 3), "sizes": np.bincount(l).tolist(), "ari_vs_instructor_labels": round(adjusted_rand_score(M.instructor_label[has], l[has.values]), 3) if has.sum() > 5 else np.nan})
    K = pd.DataFrame(ks); K.to_csv(os.path.join(out, "tables", "clusters_code_k.csv"), index=False); S["clusters_k"] = K.to_dict("records")
    kbest = int(K.sort_values("silhouette", ascending=False).iloc[0].k); l = KMeans(kbest, n_init=50, random_state=SEED).fit_predict(X); M["cluster"] = l
    order = M.groupby("cluster")["total_features"].mean().sort_values(ascending=False).index.tolist(); names = {order[0]: "validating"}
    for i, c in enumerate(order[1:]): names[c] = "non-validating" if kbest == 2 else f"cluster {i+2}"
    M["cluster"] = M.cluster.map(names); M[["student", "cluster"]].to_csv(os.path.join(out, "tables", "cluster_assignment.csv"), index=False)
    prof = M.groupby("cluster").agg(n=("student", "size"), coverage_mean=("total_features", "mean"), loc_mean=("loc", "mean"), **{c: (c, "mean") for c in CHECKS}).round(2)
    gg = M[M.grade.notna()].groupby("cluster")["grade"].agg(["count", "mean", "std"]).round(1).add_prefix("grade_"); prof = prof.join(gg); prof.to_csv(os.path.join(out, "tables", "cluster_profile.csv")); S["cluster_profile"] = prof.round(2).to_dict("index")
    groups = [g.grade.dropna().values for _, g in M.groupby("cluster")]
    if kbest == 2 and all(len(g) > 1 for g in groups):
        a, b = M[M.cluster == "validating"].grade.dropna(), M[M.cluster == "non-validating"].grade.dropna(); U, pu, d = two_group(a, b)
        S["cluster_grade_test"] = {"validating_mean": round(a.mean(), 1), "non_validating_mean": round(b.mean(), 1), "mann_whitney_U": U, "p": round(pu, 4), "cohen_d": round(d, 2)}
    else:
        H, pk = stats.kruskal(*groups); S["cluster_grade_test"] = {"kruskal_H": round(H, 2), "p": round(pk, 4)}
    pd.crosstab(M.instructor_label.replace("", "none"), M.cluster).to_csv(os.path.join(out, "tables", "cluster_vs_instructor_label.csv"))
    # 4b robustness of the code clustering to the feature set (derived and redundant variables removed)
    ref2 = KMeans(2, n_init=50, random_state=SEED).fit_predict(X); ROB = cluster_robustness(M, ref2)
    ROB.to_csv(os.path.join(out, "tables", "clusters_code_robustness.csv"), index=False); S["cluster_robustness"] = ROB.to_dict("records")
    # 4c outcome without the overlapping rubric components, and 4d prior-achievement adjustment (only when the columns exist)
    T, s = reduced_grade_analysis(M)
    if T is not None: T.to_csv(os.path.join(out, "tables", "cluster_reduced_grade.csv"), index=False); S["reduced_grade"] = s
    T, s = prior_adjustment(M)
    if T is not None: T.to_csv(os.path.join(out, "tables", "prior_adjustment.csv"), index=False); S["prior_adjustment"] = s
    Xd = StandardScaler().fit_transform(C[DIALOGUE].fillna(0).values.astype(float)); kd = []
    for k in (2, 3, 4):
        ld = KMeans(k, n_init=50, random_state=SEED).fit_predict(Xd); Cg = C.assign(cl=ld); Cg = Cg[Cg.grade.notna()]
        pk = stats.kruskal(*[g.grade.values for _, g in Cg.groupby("cl")])[1] if Cg.cl.nunique() > 1 else np.nan
        kd.append({"k": k, "silhouette": round(silhouette_score(Xd, ld), 3), "sizes": np.bincount(ld).tolist(), "grade_kruskal_p": round(pk, 3)})
    KD = pd.DataFrame(kd); KD.to_csv(os.path.join(out, "tables", "clusters_dialogue_k.csv"), index=False); S["clusters_dialogue"] = KD.to_dict("records")
    # 5 figures
    plt.rcParams.update({"font.size": 8.5, "font.family": "serif"}); jit = rng.normal(0, .07, len(M))
    fig, ax = plt.subplots(figsize=(3.45, 2.5)); cols = {"validating": ("o", "#1b6ca8"), "non-validating": ("s", "#c0392b")}
    for c, sub in M[M.grade.notna()].groupby("cluster"):
        mk, colr = cols.get(c, ("^", "#7f8c8d")); ax.scatter(sub.total_features + jit[:len(sub)], sub.grade, marker=mk, s=26, alpha=.85, color=colr, edgecolor="k", linewidth=.4, label=f"{c} (n={len(sub)})")
    ax.set_xlabel("Validation checks implemented (0–8)"); ax.set_ylabel("Instructor grade"); ax.set_xticks(range(0, 9)); ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "figures", "coverage_vs_grade.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(out, "figures", "coverage_vs_grade.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
    if kbest == 2:
        fig, ax = plt.subplots(figsize=(3.45, 2.6)); y = np.arange(len(CHECKS)); v = M[M.cluster == "validating"][CHECKS].mean().values * 100; nv = M[M.cluster == "non-validating"][CHECKS].mean().values * 100
        ax.barh(y + .18, v, height=.36, color="#1b6ca8", label=f"validating (n={(M.cluster=='validating').sum()})"); ax.barh(y - .18, nv, height=.36, color="#c0392b", label=f"non-validating (n={(M.cluster=='non-validating').sum()})")
        ax.set_yticks(y); ax.set_yticklabels([LABEL[c] for c in CHECKS]); ax.set_xlabel("Students implementing the check (%)"); ax.set_xlim(0, 100); ax.invert_yaxis(); ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(out, "figures", "checks_by_cluster.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(out, "figures", "checks_by_cluster.png"), dpi=200, bbox_inches="tight"); plt.close(fig)
    json.dump(S, open(os.path.join(out, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps(S, indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=os.path.join(ROOT, "data", "processed", "students40.csv"))
    ap.add_argument("--whole", default=os.path.join(ROOT, "data", "processed", "dialogue_whole40.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "main")); ap.add_argument("--exclude", default="")
    a = ap.parse_args(); main(a.data, a.whole, a.out, [int(x) for x in a.exclude.split(",") if x.strip()])
