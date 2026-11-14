# Design and architecture

Technical notes for people who want to understand, reproduce or extend the audit. The overview and results are in the main README; the story of what went wrong is in the learnings.

## 1. Goal

Measure which brands language models recommend, how much that depends on the model and on how the question is asked, and whether established companies get more than their share. The unit of measurement is the brand mention in a model's answer, and the headline metric is **Share of Model**: the share of answers (or mentions) that name a brand, in the way share of voice works for advertising.

The design is shaped by three constraints: free or cheap compute only, a single researcher, and results that must survive scrutiny. So the pipeline favours reliability, resumability and audit trails over speed.

![Architecture](images/architecture.png)

## 2. Decisions and the reasons for them

| Decision | Why |
|---|---|
| Deterministic call IDs: a hash of prompt, model, sample number, mode and generation settings | Planning twice adds nothing; stopping and restarting is safe; changing settings creates new calls instead of silently mixing old and new answers |
| Plan first, then run: the full to-do list is stored before any model is called | A run only does what is pending, so a crash loses at most the answer in flight |
| Each answer saved in one transaction with its raw text | Parsing can be redone later without asking the model again; a high reject rate becomes a parser question, not a GPU bill |
| One database per channel (laptop, Kaggle, cloud), merged by call ID | The database engine allows one writer per file, and the three channels run at the same time |
| Frozen prompt after a pilot | Any change to the prompt text invalidates collected answers |
| Compact single-line JSON answers, up to five brands, with company, product, website and a short reason | Long indented JSON was truncated by small models (49% valid at first, 95–100% after the change) |
| Temperature 0.7 and repeated samples | One answer is mostly noise; repeats measure the run-to-run variation that every result must be judged against |
| Raw answers never edited, everything after rebuilt on demand | A matching mistake costs seconds to fix, not a re-run |
| Brand matching in layers, with a human decision above every automatic step | Code does the repeatable work; people settle genuine ambiguity; every decision is stored with its author |
| Match external records on the official website, never on the name | Names alone link Mint to a herb |
| Statuses carry evidence and an author | "No evidence" is not "does not exist"; readers can filter to human decisions |
| Split by prompt in every ML evaluation | Answers to the same question are near-copies; a random split leaks |

## 3. Data collection

**Prompt matrix.** 648 prompts = 3 categories (CRM, ecommerce platforms, personal finance apps) × 4 buying stages (discovery, comparison, alternatives, purchase intent) × 3 personas (student, early-stage startup, enterprise CTO) × 3 localities (global, India, USA) × 2 framings (neutral, quality-focused) × 3 wordings. Each model answers about 1,080 times, with repeats rotating the wording.

**Models.** 14 models from 12 labs, in three groups for the charts: open data (the OLMo family, whose training data is public), open weights, and API only.

| Channel | Models |
|---|---|
| Laptop (Ollama, 4 GB GPU, heat-limited) | Qwen3 4B, Phi-4-mini, OLMo 2 1B |
| Kaggle (2 × T4) | OLMo 2 7B, OLMo 3 7B, Granite 3.3 8B, Falcon3 10B, Yi 1.5 9B, Mistral Nemo 12B, Llama 3.1 8B |
| Cloud APIs | gpt-oss 20B, Gemini 3.1 Flash-Lite, Nemotron 3.5 30B-A3B, MiniMax M3.1 Flash |

**Reliability.** Rate-limit answers are retried without using up the retry budget; network and bad-output failures count as attempts. API keys appear only as labels. The laptop run reads the GPU temperature and pauses above 80 °C. Kaggle runs one model per fresh session because of a read-only filesystem problem with large downloads.

**Parsing.** The parser tries normal JSON first. If that fails it unwraps a list wrapped around the answer, repairs a known key-quote slip, and ignores stray closing braces. This recovered usable answers from about 66% to 98.7% on Kaggle without any new GPU time, and runs only when the normal parse fails, so answers that already parsed are unchanged.

## 4. From mentions to brands

![Brand matching and verification](images/brand_matching.png)

**Matching layers** (code, repeatable):
1. Clean the name: case, punctuation, legal suffixes.
2. Group by the brand's own website. Subdomains of a brand's own site are kept if the brand name appears in the label. Sites shared by many unrelated names, and placeholder sites, are ignored and those mentions assigned by name.
3. Join the same name on the same site; ignore spacing (CommerceLayer = Commerce Layer).
4. Suggest merges (near-duplicates, product-of-company) into a review queue. Rules keep the queue short enough for a person: extra websites must hold at least 15% of a brand and 20 mentions before a brand is flagged.

Every merge decision is stored with its origin (script, assistant, researcher) and can be undone. Mentions keep the brand as named, and products are not rolled up silently: "Mint" stays separate from "Intuit" because both are incumbents and labelling Mint a small brand would hide the effect being measured.

**Verification** (evidence ladder): a website check on every brand; Wikidata and App Store records accepted only when the official website matches; a blind web search that is given the name, category and website but not my conclusion; and a human decision that overrides any earlier step. Each brand ends with one status: active, wrong website, wrong name, acquired or renamed, discontinued, real but a different business, ambiguous name, no evidence, unclear, or confirmed not real. A separate current-status check of the 80 most-mentioned brands records whether each still exists under that name, and what exactly changed (company, product line or edition). A website that loads is not proof the product is still offered: mint.intuit.com loads, but tells visitors Mint has been reimagined on Credit Karma, so Mint is recorded as folded into Credit Karma, not as a vanished brand.

## 5. Company facts and the incumbent flag

Facts come from Wikidata (founding year, staff, listing, owner, with the website-match rule), Wikipedia pageviews (monthly average 2024–2025 of the matched article, minimum 100 a month), and one web search per brand for the top 200 brands, summarised into the same fields from several pages. Each value is the most common across pages and the number of agreeing pages is stored.

An **incumbent** meets at least two of: founded in 2013 or earlier, 1,000 or more staff, publicly listed, owned by a larger company. The year is set because the models were trained around 2023–24, so a company founded by 2013 was already ten years old. "Owned by a larger company" comes from a curated list of clear cases because search-derived parent names are too noisy; private-equity owners do not count. Results are reported under the alternatives (one, two or three criteria; cutoffs 2010, 2013, 2015).

![Data model](images/data_model.png)

## 6. Analysis methods

| Question | Method | Why this method |
|---|---|---|
| How concentrated is each category? | Share of the top brands, concentration index (HHI), Gini, effective number of brands, brands needed for 80%, power-law slope; intervals by resampling prompts | Prompts, not mentions, are the independent unit |
| What drives which brand comes first? | Chance-corrected normalised mutual information between each factor and the first-place brand, with a permutation test | Comparable across factors with different numbers of levels |
| Do models agree? | Top-40 overlap (Jaccard) between model pairs; Jensen–Shannon divergence; hierarchical clustering and a 2-D map | Rank-aware agreement without assuming a distribution |
| Is an answer stable? | Overlap between repeats of the same prompt versus across prompts | Separates model noise from prompt effects |
| What do models say and why? | Log-odds of words in the reasons with an informative prior | Stable for rare words |
| Which brands go together? | Lift matrix of co-recommendation, ordered by detected groups | A network drawing was unreadable |
| Dead brands? | Share of mentions to a retired product (shut down, renamed or folded into another), Wilson intervals, chi-square and Cramér's V by factor | Proportions with honest uncertainty |
| Incumbent bias? | Share of mentions to incumbents by model and factor; a binomial model with all factors and errors clustered by prompt | Tests each factor while holding the others |
| Does fame explain it? | Rank correlation within category; nested models scored on brands they have not seen | Pooling categories mixes unrelated brands |
| Do older models say more retired names? | Rank correlation with training cutoff and release date | Exploratory: few models, cutoffs often unpublished |
| Can a model be recognised? | Gradient-boosted trees on brands and writing style, compared with a logistic baseline; SHAP for signature brands | Shows whether models are interchangeable |
| Can prompt factors explain a model's first pick? | Readable decision trees, boosted trees, drop-one-factor importance, a within-prompt ceiling | Gives an interpretable surrogate per model |
| Does training-data exposure explain recommendations? | Exact brand-phrase counts in the OLMo 2 pretraining data (public text index) for the 200 most-mentioned brands; rank correlation with the model's mention counts within market, bootstrap intervals | Tests exposure directly, where fame is only a stand-in; possible only for models with public, indexed training data |
| Do the headline numbers survive other choices? | Recompute without unverified brands, with only confirmed brands, and with products at parent level | Robustness |

Every ML score is on prompts the model has not seen (grouped folds). The surrogate's ceiling is each answer predicted from the same model's other answers to the same prompt, so an answer never predicts itself.

## 7. Reproducibility and quality

- The test suite covers the planner, the parser, the matcher, verification, finalisation, enrichment, the statistics and the ML helpers. Tests with fake models caught real bugs before any real API was called.
- Integrity checks (no duplicate calls, every mention mapped once) must read zero after every run.
- The shared data folder is rebuilt by one command and carries a data dictionary. Diagrams are generated by code.
- The commands in the README rebuild everything from the raw answers.

## 8. Validity and limits

- API answers are not what consumer chat apps show: those add search, memory and system prompts. The planned web-grounded comparison narrows this gap but cannot close it.
- Prompts that name a brand ("alternatives to Mint") will mention it and are analysed with that in mind.
- Staleness is measured against today, not against the model's training date: a model trained before March 2024 could not know that Mint had closed.
- Company facts are rough for staff counts and incomplete beyond the top 200 brands; incumbent results cover 93% of mentions.
- The brand-matching accuracy was measured on a deliberately hard sample of close-looking pairs, so it understates accuracy over mentions.
- "No evidence" means no evidence found, not invented.
- Optional experiments (name swap, fictional brands, web-grounded versus closed-book) are designed but not yet run.

## 9. Notable learnings

- **Brand matching, not prompting, was the hard part.** Sending 15,000 prompts took a day; deciding that "Zoho CRM", "Zoho One" and "zoho.com" are one brand, and that Mint is not Intuit, took most of the project.
- **Read the rejects before re-running.** A third of the Kaggle answers failed to parse, and every rejection was a consistent model slip. A fallback parser recovered 98.7% with no new compute.
- **A live website proves little.** Mint's address still loads and points to Credit Karma. Checks based on websites showed 0.9% of mentions as stale; a dated current-status check showed 8.4%.
- **Split by prompt, and keep the ceiling fair.** Answers to the same question are near-copies, so scores are measured on unseen prompts, and a surrogate's ceiling predicts each answer from the model's other answers to the same prompt.
