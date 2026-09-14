"""Deterministic detectors for the eight server-side validation checks of the hotel-booking task.

RULES holds the regular expressions; detect_checks() produces the dataset values and check_evidence() the matching lines.
"""
import re

CHECKS = [
    "feat_empty_isset",              # empty()/isset() on a submitted field, or a comparison of a field with the empty string
    "feat_type_validation",          # numeric/type check or cast of a submitted value
    "feat_sanitization",             # htmlspecialchars/trim/filter_input/... on input or output
    "feat_checkin_before_checkout",  # explicit comparison of the two dates, or a nights<=0 guard
    "feat_past_date",                # comparison with the current date (server) or a min attribute set from the server date (any file)
    "feat_nights_calc",              # date difference converted to nights
    "feat_price_mapping",            # room type mapped to a nightly rate (PHP mapping, or numeric option values in the form, any file)
    "feat_budget_compare",           # total cost compared with the budget
]
LABELS = {"feat_empty_isset": "Empty-field check", "feat_type_validation": "Type validation", "feat_sanitization": "Input sanitisation",
          "feat_checkin_before_checkout": "Check-in before check-out", "feat_past_date": "Past-date rejection",
          "feat_nights_calc": "Nights calculation", "feat_price_mapping": "Room-price mapping", "feat_budget_compare": "Budget comparison"}
# weights of the composite server score (those of the original manual audit)
WEIGHTS = {"feat_empty_isset": 3, "feat_type_validation": 3, "feat_sanitization": 3, "feat_checkin_before_checkout": 4,
           "feat_past_date": 3, "feat_nights_calc": 2, "feat_price_mapping": 3, "feat_budget_compare": 3}

_CMP = r"(?<![-=<>?!])(<=|>=|<|>)(?![=?a-zA-Z/])"          # a comparison operator, not part of -> => <?php or an HTML tag
_POSTV = r"\$_(POST|GET|REQUEST)\s*\[\s*['\"]?\w*"
_VAR = r"(\$\w*|" + _POSTV + r")"
_IN = r"(check_?in|checkin|arriv\w*|start\w*|from\w*|in_?date|date_?in|cin\b|ci\b|begin\w*)"
_OUT = r"(check_?out|checkout|depart\w*|end\w*|to_?date|out_?date|date_?out|cout\b|co\b|leav\w*)"
_TODAY = (r"(strtotime\s*\(\s*['\"](today|now|midnight)['\"]\s*\)|date\s*\(\s*['\"][Yy][-/][mM][-/][dD]['\"]\s*\)|\btime\s*\(\s*\)"
          r"|new\s+DateTime\s*\(\s*(['\"](now|today)['\"])?\s*\)|date_create\s*\(\s*(['\"](now|today)['\"])?\s*\)"
          r"|\$(today|now|current\w*|todays?_?date|date_today|cur\w*date)\b)")

# (pattern, scope, flags): scope "php" = the PHP source, "both" = PHP and HTML together
RULES = {
    "feat_empty_isset": [
        (r"\b(empty|isset)\s*\(\s*(\$_(POST|GET|REQUEST)|\$\w*(room|check|date|budget|type|in|out|cost|price|night)\w*)", "php", re.I),
        (r"(\$\w*(room|check|date|budget|type|in|out|name)\w*|\$_(POST|GET|REQUEST)\s*\[[^\]]+\])\s*(===|==|!==|!=)\s*(''|\"\")", "php", re.I)],
    "feat_type_validation": [
        (r"\b(is_numeric|is_int|is_float|is_string|ctype_digit|ctype_alpha|filter_var|intval|floatval)\s*\(|\(\s*(int|float|integer|double)\s*\)\s*\$", "php", 0)],
    "feat_sanitization": [
        (r"\b(htmlspecialchars|htmlentities|strip_tags|trim|filter_input|addslashes|stripslashes|mysqli_real_escape_string)\s*\(|FILTER_SANITIZE", "php", 0)],
    "feat_checkin_before_checkout": [
        (_VAR + _IN + r"\w*[^\n;]{0,60}?" + _CMP + r"[^\n;]{0,60}?" + _VAR + _OUT, "php", re.I),
        (_VAR + _OUT + r"\w*[^\n;]{0,60}?" + _CMP + r"[^\n;]{0,60}?" + _VAR + _IN, "php", re.I),
        (r"\$\w*(night|day|diff|duration|interval|stay|length)\w*\s*(<=|<|==)\s*[01]\b|->invert\b|\$\w*(diff|days)\w*\s*<\s*0", "php", re.I)],
    "feat_past_date": [  # plus the statement-level rule: a "today" expression and a comparison in the same PHP statement
        (r"\bmin\s*=\s*[\"']?\s*(<\?(php|=)|\d{4}-\d{2}-\d{2})", "both", re.I),
        (r"\.min\s*=|setAttribute\(\s*[\"']min", "both", re.I)],
    "feat_nights_calc": [
        (r"->diff\s*\(|date_diff\s*\(|DateInterval|->days\b|/\s*\(?\s*(60\s*\*\s*60\s*\*\s*24|24\s*\*\s*60\s*\*\s*60|86400)|strtotime\s*\([^)]*\)\s*-\s*strtotime", "php", re.I)],
    "feat_price_mapping": [
        (r"(standard|deluxe|suite|executive)['\"]?\s*=>\s*\d|case\s*['\"]?(standard|deluxe|suite)|==\s*['\"](standard|deluxe|suite)['\"]|\$\w*(price|rate|cost)\w*\s*=\s*(100|150|200)\b", "php", re.I),
        (r"<option[^>]*value\s*=\s*[\"']?(100|150|200)\b", "both", re.I)],
    "feat_budget_compare": [
        (r"(\$\w*budget\w*|" + _POSTV + r"budget\w*['\"]?\s*\])\s*(>=|<=|>|<|==|!=)|(>=|<=|>|<)\s*(\$\w*budget\w*|" + _POSTV + r"budget)", "php", re.I)],
}


def _scope(php: str, html: str, scope: str) -> str:
    return php if scope == "php" else php + "\n" + html


def _past_statements(php: str):
    """PHP statements that contain both a 'today' expression and a comparison operator."""
    return [st for st in php.split(";") if re.search(_TODAY, st, re.I) and re.search(_CMP, st)]


def detect_checks(php: str, html: str) -> dict:
    """Return {check: 0/1} for the eight checks."""
    f = {}
    for c in CHECKS:
        hit = any(re.search(rx, _scope(php, html, scope), flags) for rx, scope, flags in RULES[c])
        if c == "feat_past_date":
            hit = hit or bool(_past_statements(php))
        f[c] = int(bool(hit))
    return f


def check_evidence(php: str, html: str, max_lines: int = 8) -> dict:
    """Source lines (at most max_lines) on which a rule of each check matched; empty when not detected."""
    ev = {c: [] for c in CHECKS}
    for c in CHECKS:
        for rx, scope, flags in RULES[c]:
            text = _scope(php, html, scope)
            for m in re.finditer(rx, text, flags):
                start = text.rfind("\n", 0, m.start()) + 1
                end = text.find("\n", m.start())
                line = " ".join(text[start: end if end != -1 else len(text)].split())[:200]
                if line and line not in ev[c] and len(ev[c]) < max_lines:
                    ev[c].append(line)
        if c == "feat_past_date":
            for st in _past_statements(php):
                s = " ".join(st.split())[:200]
                if s and s not in ev[c] and len(ev[c]) < max_lines:
                    ev[c].append(s)
    return ev


def code_features(php: str, html: str) -> dict:
    """Eight checks, weighted server score, coverage count, size and structure of the submission."""
    f = detect_checks(php, html)
    both = php + "\n" + html
    f["server_score"] = sum(WEIGHTS[k] * f[k] for k in WEIGHTS)
    f["total_features"] = sum(f[k] for k in CHECKS)
    lines = [l.strip() for l in both.split("\n")]
    f["loc"] = len([l for l in lines if l and not l.startswith(("//", "/*", "#", "*"))])
    f["code_structure"] = 4 if ("class" in both and "function" in both) else 3 if both.count("function") > 1 else 2 if ("function" in both or f["loc"] > 30) else 1
    return f
