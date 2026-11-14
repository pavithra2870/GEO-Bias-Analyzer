# Data files

All files describe one audit: 14 language models asked the same set of brand-recommendation questions (CRM, ecommerce platforms, personal finance apps).
One row of `mentions.csv` is one brand named in one answer.

## mentions.csv  (one row per brand mention)
call_id, rank - the answer and the position of the brand in it (1 = first). prompt_id, category, stage, persona, locality, framing, paraphrase_no - the
question that was asked. model_name, lab, group, params_b, channel - the model (group: open data / open weights / API only; params_b in billions, empty for
API-only models; channel = where it was run). sample_no - repeat number of the same question. final_id, brand - the brand after merging different spellings
and product names into one. family, status - what the evidence says the brand is (see below). incumbent - the brand meets at least 2 of 4 criteria
(empty = nothing known about the brand). criteria_met - how many of the 4 (founded by 2013, 1,000+ staff, publicly listed, owned by a larger company).
stale_name - the product under this name was retired (shut down, renamed or folded into another; the brand's web address may still load, as mint.intuit.com does). stale_partial - only part of the product was renamed (Magento). india_site - the
recommended website is a .in site. domain, reason - the website and the one-line reason the model gave.

## brands.csv  (one row per final brand)
Name, status and website, how many mentions, which spellings were merged (members), and the company facts used for the incumbent flag.
- family: real (a real, active brand) / real_probable (site answers but is unreadable) / changed (shut down, acquired or renamed) / real_other_business
  (a real business uses the name, but not the product the model meant) / unverified (no evidence found; mostly names mentioned once or twice) / not_real.
- founded_year, employees, listed, owned_by: from web search (Exa) with Wikidata as fallback; `facts_from` says which. Search results can disagree
  across pages: `founded_year_pages_agreeing` and `employees_pages` count the pages behind each value. Employee counts are rough.
- owned_by: a short curated list of clear cases written from general knowledge, NOT web search. Private-equity owners are not counted.
- wikipedia_views_per_month: average monthly English Wikipedia views 2024-01 to 2025-12 of the brand's article, only where the Wikidata item's official
  website matches the brand's site.
- today_status, today_name, today_change_date: a check of the 80 most-mentioned brands for whether they still operate under that name. Read `status` and `today_status` together: `status` comes from website and record checks, so Mint shows as active_verified (its address loads) while today_status says it was folded into Credit Karma.
- decided_by: who made the status decision. Values starting with "researcher" are the author's own decisions; "assistant (...)" were made from general
  knowledge without a live check; "google (unreviewed)" was a Google answer not yet reviewed; "gemini", "claude_web_search" are model-assisted checks. Empty = not hand-decided: the status comes from the automatic website check or a lookup (family tells which level of evidence).

## prompts.csv, models.csv
The 648 prompts with their factors and full text, and the 14 models with size, lab and run channel.
