"""Turn parser for saved student-ChatGPT conversations and the 21 dialogue features.

parse_turns() handles the ChatGPT web export ("You said:" / "<name> said:") and "Student:" / "ChatGPT:" transcripts.
dialogue_features() applies the pattern definitions of the original pipeline to a list of messages; the dataset uses
the student turns only. whole_transcript_messages() rebuilds the merged messages used in the contamination ablation.
"""
import re

FEATURES = ["conv_depth", "refinements", "conceptual_qs", "code_requests", "deep_q_ratio", "self_explain_per100",
            "comparative_per100", "metacog_per100", "error_repair_chain_count", "ai_challenge_rate", "validation_seeking",
            "mentions_testing", "synthesis_integration", "discusses_requirements", "causal_reasoning", "evaluation_judgment",
            "uses_conditional_thinking", "problem_decomposition", "alternative_consideration", "edge_case_thinking",
            "ct_patterns_per_100_words"]

# pattern definitions of the original pipeline, unchanged
PATTERNS = {
    "self_explain": r"(because|so that|therefore|thus|which means|the reason is|in order to|this is why)",
    "comparative": r"(compare|versus|vs\.|difference|trade-off|alternative|pros and cons|better than|worse than|instead of)",
    "metacognitive": r"(I think|I realize|I\'m not sure|I might be wrong|let me check|I misunderstood|I learned|I need to)",
    "causal": r"(because|due to|therefore|leads to|results in|causes|since|as a result)",
    "evaluation": r"(better|worse|prefer|trade-off|pros|cons|advantage|disadvantage|optimal|efficient)",
    "deep_questions": r"(why|how does|what if|explain|can you help me understand|what\'s the difference)",
    "refinements": r"(update|adjust|fix|change|add|remove|modify|improve|refactor)",
    "conceptual_questions": r"(why|how|what\'s the best|what if|explain|concept|principle)",
    "code_requests": r"(write|provide|give me|generate|create|show me|code|implement)",
    "validation_seeking": r"(is this correct|does this work|validate|check my|verify|review)",
    "testing_mentions": r"(test|testing|edge case|unit test|verify|QA|debug|error)",
    "challenge_ai": r"(why did you|justify|source\?|prove|show me|that\'s wrong|incorrect|disagree)",
    "synthesis": r"(combine|integrate|merge|based on the previous|building on|connecting)",
    "requirements": r"(requirement|spec|rubric|policy|business rule|criteria)",
}
_ERR = ["error", "wrong", "fix", "debug", "issue", "problem"]
_COND = ["if", "when", "unless", "suppose", "assume"]
_DECOMP = ["first", "then", "next", "step", "break down", "divide"]
_ALT = ["alternative", "another way", "different approach", "option"]
_EDGE = ["edge case", "corner case", "what if", "exception"]

_STUDENT = re.compile(r"^\s*(you said:|student\s*(\(\s*(turn\s*)?\d+\s*\))?\s*:?)\s*(.*)$", re.I)
_AI = re.compile(r"^\s*((?!you\b)[\w &/]{1,30} said:|chatgpt\s*(\(\s*(turn\s*)?\d+\s*\))?\s*:?|assistant\s*:)\s*(.*)$", re.I)


def parse_turns(text: str):
    """(turns, format): turns is an ordered list of (role, text) with role "s" (student) or "a" (assistant)."""
    turns, buf, cur = [], [], None

    def flush():
        nonlocal buf
        m = "\n".join(buf).strip()
        if m and cur:
            turns.append((cur, m))
        buf = []

    lines = text.split("\n")
    first = next(((i, "s" if _STUDENT.match(l) else "a") for i, l in enumerate(lines) if _STUDENT.match(l) or _AI.match(l)), None)
    if first is None:
        return [], "no_markers"
    # text before the first marker is the student's opening message only when that marker is an assistant marker;
    # otherwise it is interface text such as "Skip to content"
    start = 0 if first[1] == "a" else first[0]
    for line in lines[start:]:
        ms, ma = _STUDENT.match(line), _AI.match(line)
        if ms and ms.group(1).lower().startswith(("you said", "student")):
            flush(); cur = "s"; rest = ms.group(4).strip(); buf = [rest] if rest else []
        elif ma:
            flush(); cur = "a"; rest = ma.group(4).strip(); buf = [rest] if rest else []
        else:
            if cur is None and line.strip():
                cur = "s"
            if cur:
                buf.append(line)
    flush()
    fmt = "chatgpt_export" if re.search(r"^\s*you said:", text, re.I | re.M) else "student_chatgpt_markers"
    return turns, fmt


def parse_log(text: str):
    """Return (student_turns, assistant_turns, format)."""
    turns, fmt = parse_turns(text)
    return [t for r, t in turns if r == "s"], [t for r, t in turns if r == "a"], fmt


def whole_transcript_messages(turns):
    """Each student turn joined with the assistant replies that follow it (the original pipeline's messages).
    Used only for the contamination ablation."""
    msgs = []
    for role, t in turns:
        if role == "s":
            msgs.append(t)
        elif msgs:
            msgs[-1] = msgs[-1] + " " + t
    return msgs


def word_count(turns_or_msgs) -> int:
    return sum(len(m.split()) for m in turns_or_msgs)


def dialogue_features(messages) -> dict:
    """The 21 dialogue features of the original pipeline, computed on the given messages (student turns in the main analysis)."""
    msgs = [" ".join(m.split()) for m in messages if m.strip()]
    if not msgs:
        return {k: 0.0 for k in FEATURES}
    f = {"conv_depth": float(len(msgs))}
    text = " ".join(msgs); words = len(text.split())
    cnt = lambda key: float(sum(1 for m in msgs if re.search(PATTERNS[key], m, re.I)))
    f["refinements"], f["conceptual_qs"], f["code_requests"] = cnt("refinements"), cnt("conceptual_questions"), cnt("code_requests")
    total_q = sum(1 for m in msgs if "?" in m); deep_q = sum(1 for m in msgs if re.search(PATTERNS["deep_questions"], m, re.I))
    f["deep_q_ratio"] = float(deep_q / max(total_q, 1))
    f["error_repair_chain_count"] = float(sum(1 for m in msgs if any(k in m.lower() for k in _ERR)))
    f["ai_challenge_rate"] = cnt("challenge_ai") / max(len(msgs), 1)
    for name, key in [("self_explain_per100", "self_explain"), ("comparative_per100", "comparative"), ("metacog_per100", "metacognitive")]:
        f[name] = len(re.findall(PATTERNS[key], text, re.I)) * 100.0 / words if words else 0.0
    f["validation_seeking"], f["mentions_testing"] = cnt("validation_seeking"), cnt("testing_mentions")
    f["synthesis_integration"], f["discusses_requirements"] = cnt("synthesis"), cnt("requirements")
    f["causal_reasoning"] = float(len(re.findall(PATTERNS["causal"], text, re.I)))
    f["evaluation_judgment"] = float(len(re.findall(PATTERNS["evaluation"], text, re.I)))
    f["uses_conditional_thinking"] = float(sum(1 for m in msgs if any(w in m.lower() for w in _COND)))
    f["problem_decomposition"] = float(sum(1 for m in msgs if any(w in m.lower() for w in _DECOMP)))
    f["alternative_consideration"] = float(sum(1 for m in msgs if any(w in m.lower() for w in _ALT)))
    f["edge_case_thinking"] = float(sum(1 for m in msgs if any(w in m.lower() for w in _EDGE)))
    ct = [f["causal_reasoning"], f["evaluation_judgment"], f["synthesis_integration"], f["discusses_requirements"],
          f["uses_conditional_thinking"], f["problem_decomposition"], f["alternative_consideration"], f["edge_case_thinking"]]
    f["ct_patterns_per_100_words"] = sum(ct) * 100.0 / max(words, 1)
    return {k: f[k] for k in FEATURES}


LABELS = {"conv_depth": "Student turns", "refinements": "Refinement requests", "conceptual_qs": "Conceptual questions (why/how)",
          "code_requests": "Code requests", "deep_q_ratio": "Deep questions / questions", "self_explain_per100": "Self-explanation per 100 words",
          "comparative_per100": "Comparative expressions per 100 words", "metacog_per100": "Metacognitive expressions per 100 words",
          "error_repair_chain_count": "Error or fix mentions", "ai_challenge_rate": "Challenges to the assistant (rate)",
          "validation_seeking": "Validation seeking", "mentions_testing": "Testing/debugging mentions", "synthesis_integration": "Synthesis/integration",
          "discusses_requirements": "Requirements references", "causal_reasoning": "Causal expressions", "evaluation_judgment": "Evaluative expressions",
          "uses_conditional_thinking": "Conditional reasoning", "problem_decomposition": "Problem decomposition",
          "alternative_consideration": "Alternative consideration", "edge_case_thinking": "Edge-case mentions",
          "ct_patterns_per_100_words": "Critical-thinking indicators per 100 words"}


def dialogue_evidence(messages) -> dict:
    """{feature: [(message_index, message_text, [matched strings]), ...]} behind each value of dialogue_features()."""
    msgs = [" ".join(m.split()) for m in messages if m.strip()]
    rx = lambda key: [(i, m, [x.group(0) for x in re.finditer(PATTERNS[key], m, re.I)]) for i, m in enumerate(msgs) if re.search(PATTERNS[key], m, re.I)]
    kw = lambda words: [(i, m, [w for w in words if w in m.lower()]) for i, m in enumerate(msgs) if any(w in m.lower() for w in words)]
    E = {"conv_depth": [(i, m, []) for i, m in enumerate(msgs)], "refinements": rx("refinements"), "conceptual_qs": rx("conceptual_questions"),
         "code_requests": rx("code_requests"), "deep_q_ratio": rx("deep_questions"), "self_explain_per100": rx("self_explain"),
         "comparative_per100": rx("comparative"), "metacog_per100": rx("metacognitive"), "error_repair_chain_count": kw(_ERR),
         "ai_challenge_rate": rx("challenge_ai"), "validation_seeking": rx("validation_seeking"), "mentions_testing": rx("testing_mentions"),
         "synthesis_integration": rx("synthesis"), "discusses_requirements": rx("requirements"), "causal_reasoning": rx("causal"),
         "evaluation_judgment": rx("evaluation"), "uses_conditional_thinking": kw(_COND), "problem_decomposition": kw(_DECOMP),
         "alternative_consideration": kw(_ALT), "edge_case_thinking": kw(_EDGE)}
    E["ct_patterns_per_100_words"] = [e for k in ("causal_reasoning", "evaluation_judgment", "synthesis_integration", "discusses_requirements",
                                                  "uses_conditional_thinking", "problem_decomposition", "alternative_consideration", "edge_case_thinking") for e in E[k]]
    E["_questions"] = [(i, m, ["?"]) for i, m in enumerate(msgs) if "?" in m]
    return E
