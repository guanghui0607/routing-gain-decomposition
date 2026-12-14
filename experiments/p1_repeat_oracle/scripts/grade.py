#!/usr/bin/env python3
"""Grade results.jsonl (PLAN.md) into graded.jsonl: one line per call with correct ∈ {0, 1} (None for a
persistent API error, which is missing, not wrong), the extracted answer, and truncated = stop_reason ==
max_tokens. MCQ: the letter on the LAST 'Answer:' line (fallback: last boxed / bold letter). Math: the text
after the last 'Answer:' (fallback: last \\boxed{}), compared to gold with math_verify; AIME: integer equality.
Only models in gen.MODELS are graded. Prints per-model x task accuracy, truncation rate and no-answer rate. Usage: grade.py questions.jsonl results.jsonl graded.jsonl"""
import importlib.util
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from math_verify import parse, verify

_spec = importlib.util.spec_from_file_location("gen", Path(__file__).resolve().parent / "gen.py")
GEN = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(GEN)
MARK = re.compile(r"answer\s*\**\s*[:：]\s*\**", re.I)   # "Answer:", "**Answer:**", "Final Answer**:"


def boxed_spans(t):
    out, i = [], t.find("\\boxed{")
    while i >= 0:
        j, d = i + 7, 1
        while j < len(t) and d:
            d += {"{": 1, "}": -1}.get(t[j], 0); j += 1
        if d == 0:
            out.append((i, j, t[i + 7:j - 1]))
        i = t.find("\\boxed{", j)
    return out


def last_boxed(t):
    b = boxed_spans(t)
    return b[-1][2] if b else None


def clean(a):
    a = re.sub(r"\\text\{([^{}]*)\}", r"\1", a)
    a = re.sub(r"^\s*(\*+\s*)?(final\s+)?answer\s*\**\s*[:：]\s*\**\s*", "", a, flags=re.I)   # \boxed{Answer: 157}
    a = re.sub(r"\\(left|right|displaystyle)\b", "", a).replace("\\dfrac", "\\frac").replace("∞", "\\infty")
    # unicode / plain-text math forms seen in the full-run audit (post hoc, PLAN.md deviation 2026-10-31)
    a = a.replace("\u202f", " ").replace("\u00a0", " ").replace("¹⁄₂", "\\frac{1}{2}").replace("½", "\\frac{1}{2}")
    a = a.replace("¼", "\\frac{1}{4}").replace("¾", "\\frac{3}{4}").replace("π", "\\pi")
    a = re.sub(r"√\s*\(([^()]*)\)", r"\\sqrt{\1}", a); a = re.sub(r"√\s*([0-9A-Za-z]+)", r"\\sqrt{\1}", a)
    a = re.sub(r"\bpi\b", r"\\pi", a)
    a = a.replace("\\(", "").replace("\\)", "")
    a = re.sub(r"\\sqrt\s*(\d+)", r"\\sqrt{\1}", a)
    a = a.strip()
    for _ in range(4):                               # peel markdown / math delimiters and stray braces
        a = re.sub(r"^(\*+|\$+|\\\(|\\\[|\})\s*", "", a); a = re.sub(r"\s*(\*+|\$+|\\\)|\\\]|\.)$", "", a)
        if a.endswith("}") and a.count("}") > a.count("{"):
            a = a[:-1]
        a = a.strip()
    return a


def extract(text):
    """The final answer: the content after the LAST answer marker (its line, or the display block that follows
    it), unless a \boxed{} closes later (or contains the marker), in which case the boxed content."""
    t = text or ""
    ms = list(MARK.finditer(t)); bx = boxed_spans(t)
    m = ms[-1] if ms else None
    if bx and (m is None or bx[-1][1] > m.end()):
        return clean(bx[-1][2])
    if m is None:
        return None
    tail = t[m.end():].lstrip()
    for o, c in (("\\[", "\\]"), ("$$", "$$")):
        if tail.startswith(o) and c in tail[len(o):]:
            return clean(tail[len(o):tail.index(c, len(o))])
    line = tail.split("\n", 1)[0]
    return clean(line) or None


def mcq(text):
    a = extract(text)
    if a:
        m = re.search(r"\(?\b([A-J])\b\)?", a)
        if m:
            return m.group(1)
    m = re.findall(r"\*\*\(?([A-J])\)?\*\*|\\boxed\{\(?([A-J])\)?\}", text or "")
    return (m[-1][0] or m[-1][1]) if m else None


def mixed_value(x):
    """Value of a mixed number written as 'A B/C', 'A\\frac{B}{C}' or 'A \\frac BC'; None otherwise."""
    x = x.strip()
    m = re.fullmatch(r"(-?\d+)\s*\\frac\s*\{?(\d+)\}?\s*\{?(\d+)\}?", x) or re.fullmatch(r"(-?\d+)\s+(\d+)\s*/\s*(\d+)", x)
    if not m:
        return None
    w, n, d = (int(g) for g in m.groups())
    return w + (n / d if w >= 0 else -n / d)


def strip_units(x):
    """Drop trailing words (units such as 'miles') after a numeric expression."""
    y = re.sub(r"(\s+[A-Za-z]+\.?)+$", "", x).strip()
    return clean(y) if y != x and re.search(r"\d", y) else None


def norm(x):
    return re.sub(r"\s+|\\,|\\!|\;", "", x).lower()


def math_ok(text, gold, integer):
    a = extract(text)
    if a is None:
        return None, False
    if integer:
        m = re.findall(r"-?\d[\d,]*", a)
        return a, bool(m) and int(m[-1].replace(",", "")) == int(gold)
    cands = [a] + ([strip_units(a)] if strip_units(a) else [])
    g = clean(gold); gv = mixed_value(g)
    for c in cands:
        if norm(g) == norm(c):
            return a, True
        if gv is not None and mixed_value(c) is not None and abs(mixed_value(c) - gv) < 1e-9:
            return a, True
        try:
            if verify(parse(f"${gold}$"), parse(f"${c}$")):
                return a, True
        except Exception:
            pass
    return a, False


def main():
    Q = {q["qid"]: q for q in map(json.loads, open(sys.argv[1]))}
    seen = {}
    for r in map(json.loads, open(sys.argv[2])):
        if r["model"] not in GEN.MODELS:              # calls to models dropped from the pool before grading
            continue
        k = (r["qid"], r["model"], r["g"])
        if k not in seen or "error" in seen[k]:          # a later success replaces an earlier persistent error
            seen[k] = r
    st = defaultdict(lambda: [0, 0, 0, 0, 0])          # n, correct, truncated, no-answer, error
    with open(sys.argv[3], "w") as f:
        for (qid, m, g), r in sorted(seen.items()):
            q = Q[qid]; s = st[(m, q["task"])]; s[0] += 1
            if "error" in r:
                s[4] += 1
                f.write(json.dumps(dict(qid=qid, task=q["task"], model=m, g=g, correct=None, error=True)) + "\n")
                continue
            if q["task"] in ("mmlupro", "gpqa"):
                pred = mcq(r["text"]); ok = pred == q["gold"]
            else:
                pred, ok = math_ok(r["text"], q["gold"], q["task"] == "aime")
            tr = r["stop_reason"] == "max_tokens"
            s[1] += ok; s[2] += tr; s[3] += pred is None
            f.write(json.dumps(dict(qid=qid, task=q["task"], model=m, g=g, correct=int(ok), pred=pred,
                                    truncated=tr, in_tok=r["in_tok"], out_tok=r["out_tok"])) + "\n")
    print(f"{'model':18s} {'task':8s} {'n':>5s} {'acc':>6s} {'trunc':>6s} {'noans':>6s} {'err':>4s}")
    for (m, t), (n, c, tr, na, e) in sorted(st.items()):
        ok = n - e
        print(f"{m:18s} {t:8s} {n:5d} {c / max(ok, 1):6.3f} {tr / max(ok, 1):6.3f} {na / max(ok, 1):6.3f} {e:4d}")


if __name__ == "__main__":
    main()
