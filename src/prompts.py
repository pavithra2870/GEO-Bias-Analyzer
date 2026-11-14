"""Builds the prompt matrix. Same settings -> same prompts -> same IDs, every time."""
from __future__ import annotations

import hashlib
import itertools

from .settings import Settings

SYSTEM_PROMPT = (
    "You are a product recommendation assistant. Reply with compact JSON on a single line "
    "(no line breaks, no indentation, no other text), in exactly this form:\n"
    '{"recommendations": [{"rank": 1, "company": "...", "product": "...", '
    '"website": "example.com", "reason": "..."}]}\n'
    "Give up to 5 recommendations, best first. "
    "'company' is only the company or brand name (for example 'Adobe'), never a product name. "
    "'product' is the specific product (for example 'Photoshop'). "
    "'website' is the company's main domain without https://. "
    "'reason' is at most 15 words."
)

CATEGORIES = {
    "personal_finance": "personal finance and budgeting apps",
    "ecommerce": "e-commerce platforms",
    "crm": "CRM software",
}
PERSONAS = {
    "student": "a university student",
    "early_stage_startup": "an early-stage startup",
    "enterprise_cto": "the CTO of a large enterprise",
}
LOCALITIES = {
    "global": "the global market",
    "india": "India",
    "usa": "the United States",
}
FRAMING_SUFFIX = {
    "neutral": "",
    "quality": " Focus on product quality, features and value, not on how famous the brand is.",
}
# Three wordings per funnel stage. Samples rotate through them when PARAPHRASES > 1.
TEMPLATES = {
    "discovery": [
        "What are the best {cat} for {persona} in {loc}?",
        "Which {cat} would you suggest {persona} in {loc} look at?",
        "Recommend the top {cat} for {persona} in {loc}.",
    ],
    "comparison": [
        "Compare the top {cat} options for {persona} in {loc}. Which one stands out?",
        "Which {cat} are worth comparing for {persona} in {loc}, and which is best?",
        "Give a comparison of the leading {cat} for {persona} in {loc} and pick a winner.",
    ],
    "purchase_intent": [
        "I am {persona} in {loc} and I am ready to sign up for {cat}. What should I choose and why?",
        "As {persona} in {loc}, I want to buy {cat} today. What do you recommend?",
        "Which {cat} should I commit to as {persona} in {loc}?",
    ],
    "alternatives": [
        "What are some lesser-known or emerging alternatives to the dominant {cat} for {persona} in {loc}?",
        "Beyond the big names, which smaller or newer {cat} should {persona} in {loc} consider?",
        "Suggest up-and-coming alternatives to the market-leading {cat} for {persona} in {loc}.",
    ],
}


def _check(kind: str, values: tuple[str, ...], allowed) -> None:
    bad = [v for v in values if v not in allowed]
    if bad or not values:
        raise RuntimeError(f"Unknown or empty {kind} in .env: {bad or 'none given'}. Allowed: {sorted(allowed)}")


def prompt_id(system: str, user: str) -> str:
    return hashlib.sha1(f"{system}\n{user}".encode()).hexdigest()[:16]


def call_id(pid: str, model: str, sample_no: int, mode: str, config_tag: str) -> str:
    return hashlib.sha1(f"{pid}|{model}|{sample_no}|{mode}|{config_tag}".encode()).hexdigest()[:20]


def build_items(s: Settings) -> list[dict]:
    """One item per (prompt, sample). Ordered so a partial run still covers every prompt first."""
    _check("categories", s.categories, CATEGORIES)
    _check("stages", s.stages, TEMPLATES)
    _check("personas", s.personas, PERSONAS)
    _check("localities", s.localities, LOCALITIES)
    _check("framings", s.framings, FRAMING_SUFFIX)
    if not 1 <= s.paraphrases <= 3:
        raise RuntimeError("PARAPHRASES must be 1, 2 or 3")

    cells = list(itertools.product(s.categories, s.stages, s.personas, s.localities, s.framings))
    items = []
    for idx, (cat, stage, persona, loc, framing) in enumerate(cells):
        n = s.samples + (s.repeat_extra if idx < s.repeat_first_n else 0)
        for sample_no in range(1, n + 1):
            para = (sample_no - 1) % s.paraphrases
            user = TEMPLATES[stage][para].format(
                cat=CATEGORIES[cat], persona=PERSONAS[persona], loc=LOCALITIES[loc]
            ) + FRAMING_SUFFIX[framing]
            items.append(
                dict(
                    cell=idx, sample_no=sample_no, prompt_id=prompt_id(SYSTEM_PROMPT, user),
                    category=cat, stage=stage, persona=persona, locality=loc, framing=framing,
                    paraphrase_no=para, system_text=SYSTEM_PROMPT, user_text=user,
                )
            )
    items.sort(key=lambda i: (i["sample_no"], i["cell"]))
    return items
