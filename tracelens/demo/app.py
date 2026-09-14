"""TraceLens Streamlit app. Run: streamlit run demo/app.py"""
import base64, html, io, os, re, sys
import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracelens import (ROOT, CHECKS, CHECK_LABELS, WEIGHTS, FEATURES, FEATURE_LABELS, GROUPS, TURN_COUNT_FEATURES, MATCH_COUNT_FEATURES,
                       EXAMPLES_DIR, EXAMPLE_TITLES, analyse, list_examples, load_submission, to_json, read_text, attributed_matches)
from dialogue_features import parse_turns

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
st.set_page_config(page_title="TraceLens", page_icon=Image.open(os.path.join(ASSETS, "tracelens_icon.png")), layout="wide")
NOTE = "Decision support for instructor review, not an automated grade. No student category is assigned."
BLUE, GREY, RED, PURPLE = "#1a73e8", "#b0b4bc", "#e05252", "#6c5ce7"

st.markdown("""<style>
.hero{background:linear-gradient(135deg,#1a73e8 0%,#6c5ce7 100%);color:#fff;border-radius:16px;padding:24px 30px;margin-bottom:14px}
.hero h1{margin:0;font-size:2.1rem;font-weight:800;letter-spacing:-.5px;color:#fff;display:flex;align-items:center;gap:14px}
.hero h1 img{height:54px;width:auto}
.hero p{margin:6px 0 12px 0;font-size:1.05rem;opacity:.95}
.pill{display:inline-block;background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.5);border-radius:999px;padding:4px 12px;font-size:.84rem;margin:0 6px 4px 0}
.cards{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px;margin:6px 0}
.card{background:#fff;border:1px solid #e6e9f0;border-radius:12px;padding:12px 14px;box-shadow:0 1px 2px rgba(16,24,40,.05)}
.card .l{font-size:.74rem;color:#667085;text-transform:uppercase;letter-spacing:.02em;min-height:2.2em}
.card .v{font-size:1.75rem;font-weight:700;color:#101828;line-height:1.25;white-space:nowrap}
.card.student .v{color:#1a73e8} .card.assistant .v{color:#7a7f8a} .card.share .v{color:#6c5ce7} .card.cov .v{color:#0f9d58}
.sharebar{display:flex;height:16px;border-radius:8px;overflow:hidden;margin:8px 0 4px 0;border:1px solid #e6e9f0}
.sharebar .s{background:#1a73e8} .sharebar .a{background:#d0d4db}
.legend{font-size:.84rem;color:#667085;margin-bottom:6px}
.turn{border:1px solid #e6e9f0;border-radius:10px;padding:10px 14px;margin:8px 0;white-space:pre-wrap;font-size:.92rem;line-height:1.45;background:#fff}
.turn.student{background:#f3f7ff;border-left:5px solid #1a73e8} .turn.assistant{background:#fafafa;border-left:5px solid #b0b4bc}
.small{color:#667085;font-size:.82rem}
mark.s{background:#ffe08a;padding:0 2px;border-radius:3px} mark.a{background:#f6b8b8;padding:0 2px;border-radius:3px}
.checks{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:6px 0 12px 0}
.chk{border-radius:12px;padding:12px 14px;border:1px solid #e6e9f0;background:#fff}
.chk.on{background:#ecfdf3;border-color:#abefc6} .chk.off{background:#f8f9fb;color:#98a2b3}
.chk .t{font-weight:600;font-size:.95rem} .chk .d{font-size:.8rem;margin-top:4px;color:#667085}
.chk.on .t::before{content:"✓ ";color:#12b76a} .chk.off .t::before{content:"✗ ";color:#98a2b3}
.callout{background:#fff8e1;border:1px solid #ffe08a;border-radius:10px;padding:10px 14px;margin:8px 0}
.foot{color:#667085;font-size:.82rem;margin-top:20px;border-top:1px solid #e6e9f0;padding-top:8px}
</style>""", unsafe_allow_html=True)


def mark(text: str, matches, cls="s") -> str:
    """HTML-escaped text with the matched strings highlighted."""
    out = html.escape(text)
    for m in sorted({x for x in matches if x}, key=len, reverse=True):
        out = re.sub(re.escape(html.escape(m)), lambda x: f'<mark class="{cls}">{x.group(0)}</mark>', out, flags=re.I)
    return out


def hbar(df, x, y, color=None, colors=None, height=None):
    ch = alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(x=alt.X(f"{x}:Q", title=None), y=alt.Y(f"{y}:N", sort=None, title=None, axis=alt.Axis(labelLimit=230)), tooltip=list(df.columns))
    if color:
        ch = ch.encode(color=alt.Color(f"{color}:N", legend=alt.Legend(orient="bottom", title=None), scale=alt.Scale(range=colors)), yOffset=alt.YOffset(f"{color}:N"))
    return ch.properties(height=height or max(220, 24 * df[y].nunique() * (2 if color else 1))).configure_view(strokeWidth=0)


def turn_block(cls, head, body_html):
    st.html(f'<div class="turn {cls}"><span class="small">{head}</span><br>{body_html}</div>')


# ---- header ----------------------------------------------------------------------------------------------------------
_logo = base64.b64encode(open(os.path.join(ASSETS, "tracelens_icon_white.png"), "rb").read()).decode()
st.html(f'<div class="hero"><h1><img src="data:image/png;base64,{_logo}" alt="TraceLens logo">TraceLens</h1><p>Source-linked evidence from a student–ChatGPT conversation and the submitted code</p>'
        '<span class="pill">Decision support, not a grade</span><span class="pill">No student category</span><span class="pill">Runs locally</span>'
        '<span class="pill">Same code as the study</span></div>')

# ---- input -----------------------------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Input")
    mode = st.radio("Source", ["Synthetic example", "Upload files"], label_visibility="collapsed")
    conv, code = "", {}
    if mode == "Synthetic example":
        ex = list_examples()
        pick_ex = st.selectbox("Example", ex, format_func=lambda d: EXAMPLE_TITLES.get(d, d.replace("_", " ").capitalize()))
        if pick_ex:
            conv, code = load_submission(os.path.join(EXAMPLES_DIR, pick_ex))
        st.caption("Two submissions written for this demonstration. They contain no student data.")
    else:
        up_conv = st.file_uploader("Saved conversation (ChatGPT export or transcript)", type=None, accept_multiple_files=False)
        up_code = st.file_uploader("Submitted code (.php, .html, .htm)", type=["php", "html", "htm"], accept_multiple_files=True)
        if up_conv is not None:
            conv = read_text(up_conv.getvalue())
        code = {f.name: read_text(f.getvalue()) for f in (up_code or [])}
        st.caption("Accepted conversation formats: the ChatGPT web export (\"You said:\" / \"ChatGPT said:\") and transcripts with \"Student:\" / \"ChatGPT:\" markers.")
    st.markdown("---")
    st.caption("Nothing leaves your machine. Detectors: `src/code_features.py`; parser and dialogue patterns: `src/dialogue_features.py`.")

if not conv and not code:
    st.info("Choose an example in the sidebar, or upload a conversation and the code files, to begin.")
    st.stop()

R = analyse(conv, code); C = R["conversation"]; CF = R["code_features"]

# ---- headline --------------------------------------------------------------------------------------------------------
share = C["student_word_share"]
share_txt = f"{100 * share:.0f}%" if share is not None else "–"
checks_txt = f"{CF['total_features']} / 8" if CF else "–"
st.html('<div class="cards">'
        f'<div class="card student"><div class="l">Student turns</div><div class="v">{C["student_turns"]}</div></div>'
        f'<div class="card assistant"><div class="l">Assistant turns</div><div class="v">{C["assistant_turns"]}</div></div>'
        f'<div class="card student"><div class="l">Student words</div><div class="v">{C["student_words"]:,}</div></div>'
        f'<div class="card assistant"><div class="l">Assistant words</div><div class="v">{C["assistant_words"]:,}</div></div>'
        f'<div class="card share"><div class="l">Student word share</div><div class="v">{share_txt}</div></div>'
        f'<div class="card cov"><div class="l">Checks in code</div><div class="v">{checks_txt}</div></div>'
        '</div>')
if share is not None:
    st.html(f'<div class="sharebar"><div class="s" style="width:{100 * share:.1f}%"></div><div class="a" style="width:{100 * (1 - share):.1f}%"></div></div>'
            f'<div class="legend"><span style="color:{BLUE}">■</span> student words &nbsp; <span style="color:#a0a4ab">■</span> assistant words</div>')
if C["format"] == "no_markers":
    st.warning("No student/assistant turn markers were recognised in the conversation, so no dialogue indicators are computed.")
elif share is not None and share < 0.5:
    st.html(f'<div class="callout">⚠️ The assistant wrote <b>{100 * (1 - share):.0f}%</b> of the words in this log. Analytics that treat the whole file as the student\'s '
            'text would mostly describe the assistant. See the comparison tab.</div>')

tabs = st.tabs(["💬 Conversation trace", "🧭 Dialogue indicators", "🧪 Code checks", "⚖️ Student-only vs whole transcript", "⬇️ Export"])

# ---- 1 conversation trace --------------------------------------------------------------------------------------------
with tabs[0]:
    st.caption(f"Format detected: `{C['format']}`. Student turns are shown in full; assistant replies are collapsed.")
    for k, t in enumerate(C["turns"]):
        if t["role"] == "student":
            turn_block("student", f"<b>Student</b> · turn {k + 1} · {len(t['text'].split())} words", html.escape(t["text"]))
        else:
            with st.expander(f"Assistant · turn {k + 1} · {len(t['text'].split())} words"):
                st.text(t["text"])

# ---- 2 dialogue indicators -------------------------------------------------------------------------------------------
with tabs[1]:
    if R["dialogue_features"] is None:
        st.info("No parseable student turns.")
    else:
        F, E = R["dialogue_features"], R["dialogue_evidence"]
        counts = pd.DataFrame([{"Indicator": FEATURE_LABELS[f], "Value": float(F[f]), "Group": g} for g, fs in GROUPS.items() for f in fs if f in TURN_COUNT_FEATURES + MATCH_COUNT_FEATURES and f != "conv_depth"])
        c1, c2 = st.columns([1.15, 1])
        with c1:
            st.markdown("**Counts on the student's turns**")
            st.altair_chart(hbar(counts, "Value", "Indicator", "Group", [BLUE, PURPLE, "#0f9d58"]), width="stretch")
        with c2:
            st.markdown("**All 21 indicators**")
            rows = [{"Indicator": FEATURE_LABELS[f], "Value": float(round(F[f], 3)), "Evidence": len(E[f])} for g, fs in GROUPS.items() for f in fs]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=520)
        st.caption("Counts are student turns matching a pattern (turn-level indicators) or matched expressions (causal, evaluative, per-100-word rates). "
                   "The patterns are those of the study's pipeline; they are lexical and approximate, which is why every value can be inspected below.")
        choice = st.selectbox("Show the evidence behind", [f for g in GROUPS.values() for f in g], format_func=lambda f: FEATURE_LABELS[f])
        ev = E[choice]
        if choice == "deep_q_ratio":
            st.markdown(f"Deep questions (why / how does / what if / explain …): **{len(ev)}** over student turns containing a question mark: **{len(E['_questions'])}**.")
        elif choice.endswith("_per100"):
            st.markdown(f"**{sum(len(e[2]) for e in ev)}** matched expressions per **{C['student_words']}** student words.")
        elif choice == "ai_challenge_rate":
            st.markdown(f"**{len(ev)}** challenging turns out of **{C['student_turns']}** student turns.")
        elif choice == "ct_patterns_per_100_words":
            st.markdown("Sum of the eight critical-thinking indicators per 100 student words; the entries below are their union.")
        if not ev:
            st.write("No matching student turn.")
        for i, m, matches in ev:
            turn_block("student", f"student turn {i + 1}" + (f" · matched: {html.escape(', '.join(sorted(set(matches))))}" if matches else ""), mark(m, matches))

# ---- 3 code checks ---------------------------------------------------------------------------------------------------
with tabs[2]:
    if CF is None:
        st.info("No code files.")
    else:
        CE = R["code_evidence"]
        st.html('<div class="checks">' + "".join(
            f'<div class="chk {"on" if CF[c] else "off"}"><div class="t">{CHECK_LABELS[c]}</div><div class="d">weight {WEIGHTS[c]} · {len(CE[c])} source line{"s" if len(CE[c]) != 1 else ""}</div></div>'
            for c in CHECKS) + "</div>")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Validation coverage", f"{CF['total_features']} / 8"); m2.metric("Weighted server score", f"{CF['server_score']} / 24")
        m3.metric("Lines of code", CF["loc"]); m4.metric("Structure score (1–4)", CF["code_structure"])
        st.caption("Files analysed: " + ", ".join(f"`{f}`" for f in R["code_files"]) + ". The eight detectors are task-specific rules for the hotel-booking assignment (Table I of the paper); "
                   "structure: 1 basic, 2 one function or more than 30 lines, 3 several functions, 4 class-based.")
        pick = st.selectbox("Show the source lines behind", CHECKS, format_func=lambda c: CHECK_LABELS[c] + (" (detected)" if CF[c] else " (not detected)"))
        if CE[pick]:
            for line in CE[pick]:
                st.code(line, language="php")
        else:
            st.write("No rule of this check matched the submitted code.")

# ---- 4 comparison ----------------------------------------------------------------------------------------------------
with tabs[3]:
    if R["dialogue_features"] is None:
        st.info("No parseable student turns.")
    else:
        F, W, X = R["dialogue_features"], R["dialogue_features_whole_transcript"], R["assistant_side_matches"]
        st.markdown("**Whole transcript** recomputes the same indicators on each student turn joined with the assistant replies that follow it, which is what a "
                    "pipeline that does not separate turns reports. Extra entries come from the assistant's words, not the student's.")
        long = pd.DataFrame([{"Indicator": FEATURE_LABELS[f], "Source": s, "Value": float(v)} for g in GROUPS.values() for f in g
                             if f in TURN_COUNT_FEATURES + MATCH_COUNT_FEATURES and f != "conv_depth" for s, v in (("Student turns only", F[f]), ("Whole transcript", W[f]))])
        c1, c2 = st.columns([1, 1])
        with c1:
            st.altair_chart(hbar(long, "Value", "Indicator", "Source", [BLUE, RED]), width="stretch")
        with c2:
            rows = [{"Indicator": FEATURE_LABELS[f], "Student": float(round(F[f], 3)), "Whole": float(round(W[f], 3)), "Assistant part": str(X[f]) if X[f] is not None else "n/a"}
                    for g in GROUPS.values() for f in g]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=520)
        turns, _ = parse_turns(conv)
        pick2 = st.selectbox("Show where the whole-transcript matches come from", [f for f in FEATURES if X.get(f) is not None], format_func=lambda f: FEATURE_LABELS[f])
        st.caption("Yellow: matched in the student's words. Red: matched in the appended assistant reply.")
        for i, m, b, labelled in attributed_matches(turns, pick2):
            body = html.escape(m[:b]) + '<span class="small"> ⟶ assistant: </span>' + html.escape(m[b:])
            for x, who in sorted(set(labelled), key=lambda z: len(z[0]), reverse=True):
                body = re.sub(re.escape(html.escape(x)), lambda z, w=who: f'<mark class="{"a" if w == "assistant" else "s"}">{z.group(0)}</mark>', body, flags=re.I)
            turn_block("assistant" if any(w == "assistant" for _, w in labelled) else "student", f"merged message {i + 1}", body[:3000])

# ---- 5 export --------------------------------------------------------------------------------------------------------
with tabs[4]:
    st.download_button("Download full analysis (JSON, with evidence)", data=to_json(R), file_name="tracelens_analysis.json", mime="application/json")
    flat = {}
    if CF: flat.update(CF)
    flat.update({"student_turns": C["student_turns"], "assistant_turns": C["assistant_turns"], "student_words": C["student_words"], "assistant_words": C["assistant_words"]})
    if R["dialogue_features"]:
        flat.update(R["dialogue_features"]); flat.update({k + "_whole": v for k, v in R["dialogue_features_whole_transcript"].items()})
    buf = io.StringIO(); pd.DataFrame([flat]).to_csv(buf, index=False)
    st.download_button("Download feature row (CSV)", data=buf.getvalue(), file_name="tracelens_features.csv", mime="text/csv")

st.html(f'<div class="foot">{NOTE} TraceLens runs the detectors and the parser of the accompanying study unchanged; the bundled examples are synthetic.</div>')
