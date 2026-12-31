"""Rule gate that decides whether a question may be split into sub-questions at all.

Most questions are answered best with one search. Splitting only pays off when a question clearly asks for several things,
so the planner model is called only when one of these patterns matches. The patterns are copied unchanged from the rule
that was tested before it was wired in (tests/test_planner_gate.py checks the copy against the frozen original).
English only; phrasing outside these patterns gets one search.
"""
from __future__ import annotations

import re

PATTERNS = {
    "comparison": r"\b(compare[sd]?|comparing|comparison between|contrast|versus|vs\.|differ(s|ence|ences)? between|how do(es)? .{0,120}\bdiffer)\b",
    "second question": r"(,\s*|\bas well as\s+)?\band (also )?(what|how|which|why|where|when|who|to what|does|do|is|are|say which)\b",
    "two question marks": r"\?.*\?",
    "each of two": r"\b(and)\b.{0,160}\beach\b|\beach\b.{0,80}\bboth\b",
}


def should_plan(question: str) -> list[str]:
    """Names of the patterns that matched. An empty list means: use one search and skip the planner."""
    q = " ".join(question.split())
    return [name for name, pattern in PATTERNS.items() if re.search(pattern, q, re.I)]
