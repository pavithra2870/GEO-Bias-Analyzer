"""Turns a model's raw reply into brand mentions. Pure function: can be re-run on stored text any time."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
MAX_MENTIONS = 5


@dataclass
class ParseResult:
    ok: bool
    error: str = ""
    mentions: list[dict] = field(default_factory=list)


def domain_of(website: str) -> str:
    w = (website or "").strip().lower()
    w = re.sub(r"^[a-z][a-z0-9+.-]*://", "", w)
    w = re.split(r"[/?#:]", w, maxsplit=1)[0].removeprefix("www.")
    return w if "." in w else ""


def _s(v) -> str:
    return "" if v is None else str(v).strip()


def _repair(chunk: str) -> str:
    """Fixes a known slip of some models: "key:""value"" or "key:"value" instead of "key":"value"."""
    chunk = re.sub(r'"(\w+):"+', lambda m: '"' + m.group(1) + '":"', chunk)
    chunk = re.sub(r'"{2,}(\s*[}\]])', lambda m: '"' + m.group(1), chunk)
    chunk = re.sub(r'"\}\}(?=\s*,)', '"}', chunk)    # extra brace closing a recommendation, more follow
    chunk = re.sub(r'"\}\}(?=\s*\])', '"}', chunk)  # extra brace on the last recommendation
    return re.sub(r'"\}\}\}?', '"}]}', chunk)         # recommendations list never closed


def _load(chunk: str):
    """Reads the first JSON value and ignores anything after it (some models add extra closing braces)."""
    return json.JSONDecoder().raw_decode(chunk)[0]


def parse(raw: str) -> ParseResult:
    text = _THINK.sub("", raw or "").strip()
    spans = sorted(
        (text.find(o), o, c) for o, c in (("{", "}"), ("[", "]")) if text.find(o) >= 0
    )  # try whichever opens first; fall back to the other
    if not spans:
        return ParseResult(False, "no JSON found")
    obj, error = None, ""
    for start, _open, close in spans:
        end = text.rfind(close)
        if end <= start:
            continue
        for chunk in (text[start:], _repair(text[start:])):
            try:
                obj = _load(chunk)
                break
            except json.JSONDecodeError as e:
                error = f"invalid JSON: {e.msg}"
        if obj is not None:
            break
    if obj is None:
        return ParseResult(False, error or "no JSON found")

    if isinstance(obj, list) and obj and all(isinstance(x, dict) and "recommendations" in x for x in obj):
        obj = obj[0]  # some models wrap the answer in a one-item list
    recs = obj.get("recommendations") if isinstance(obj, dict) else obj
    if not isinstance(recs, list):
        return ParseResult(False, "no 'recommendations' list")

    mentions = []
    for item in recs:
        if not isinstance(item, dict):
            continue
        company = _s(item.get("company"))
        if not company:
            continue
        website = _s(item.get("website"))
        mentions.append(
            dict(
                rank=len(mentions) + 1,
                company=company,
                product=_s(item.get("product")),
                website=website,
                domain=domain_of(website),
                reason=_s(item.get("reason"))[:300],
            )
        )
        if len(mentions) == MAX_MENTIONS:
            break
    if not mentions:
        return ParseResult(False, "no usable recommendations")
    return ParseResult(True, "", mentions)
