# GEO-Bias Analyzer

**Who do AI assistants recommend? I asked 14 language models about 15,000 times, and tracked every brand they named.**

Repository: https://github.com/pavithra2870/GEO-Bias-Analyzer

The project page has the full story and an interactive dashboard of every result (toggle between Story and Dashboard).

People increasingly ask a chatbot "what's the best CRM?" instead of searching the web. Whoever the model names wins the customer. This project measures who that is, how much it depends on the model and on how you ask, and whether big established companies get more than their share.

![How the audit works](docs/images/architecture.png)

## What I did

- Wrote **648 questions** in three markets (CRM software, ecommerce platforms, personal finance apps), varying the buying stage, the asker, the country and the wording.
- Asked **14 models** from 12 labs, from a 1-billion-parameter model on a laptop to cloud models, about **1,080 times each**.
- Turned **70,552 brand mentions** into **3,188 brands**, then checked which are still active, renamed, folded into another product, or shut down.
- Measured concentration, agreement, staleness, incumbent bias and fame, and tried machine learning to explain what the models do.

## What I found

- **A handful of brands take most of the mentions.** In CRM, 10 brands get 82% of them; Zoho alone gets 18%. Ecommerce is led by Shopify (17%), personal finance by YNAB (15%).
- **Which model you ask matters more than how you ask.** The model explains 18–27% of which brand comes first; persona, buying stage and country explain 3–9% each; rewording explains almost nothing.
- **Models disagree.** Two models share only about a third of their top 40 brands. 20 brands appear in the top 40 of ten or more models, 77 in only one.
- **Retired products still get recommended.** 8–11% of all mentions go to a product that was shut down, renamed or folded into another. The Mint app (closed in March 2024; its address now points to Credit Karma) was named 3,086 times. In personal finance it is about one mention in four. Gemini does this 1% of the time; the smallest model 19%.
- **Established companies get about 70% of mentions and 81% of first places**, from 50% (Gemini) to 84% (OLMo 2 1B). Enterprise-buyer prompts get the most.
- **Fame explains little.** Wikipedia pageviews track recommendations in CRM and ecommerce but not in personal finance, and age and company size predict nothing.
- **India questions send people to Indian sites.** In personal finance 13% of mentions go to .in websites, against 0.2% for global and US questions.
- **Every model has a fingerprint.** A classifier tells which of the 14 models wrote an answer 71% of the time (chance is 7%).
- **A simple rule explains most of what a model puts first.** Knowing only the category, persona, stage and country predicts a model's first pick 73% of the time on questions it has not seen.
- **Training data explains part of it.** For the two OLMo 2 models, the more often a brand appears in their training text, the more they recommend it: strongly in ecommerce (rank correlation +0.57), modestly in personal finance (+0.22 and +0.25), weakly in CRM (+0.18 and +0.29).

![Top brands per category](exports/analysis/figures/a1_top_brands.png)

![Share of mentions that go to a retired or renamed product](exports/analysis/figures/a8_staleness.png)

![Incumbent share of recommendations](exports/analysis/figures/b1_incumbent.png)

![Model fingerprinting](exports/analysis/figures/c1_fingerprint.png)

![Surrogate models](exports/analysis/figures/c2_surrogate.png)

![Training-data exposure and recommendations](exports/analysis/figures/d1_training_exposure.png)

## How it works

The pipeline plans every call first, saves each answer as it arrives, and can be stopped and restarted at any time. Raw answers are never edited; everything after them can be rebuilt in seconds.

Brand names are messy: one brand arrives as Shopify, Shopify Inc., shopify.com and Shopify Plus. Four matching layers merge them, and four checks say what each brand is.

![Brand matching and verification](docs/images/brand_matching.png)

Full design, with the reasons behind each decision, is in the technical design notes: [Design and architecture](docs/DESIGN.md). The story of what went wrong and what it taught is in [Learnings](learnings.md).

## The models

| Where it ran | Models |
|---|---|
| Laptop | Qwen3 4B, Phi-4-mini, OLMo 2 1B |
| Free Kaggle GPUs | OLMo 2 7B, OLMo 3 7B, Granite 3.3 8B, Falcon3 10B, Yi 1.5 9B, Mistral Nemo 12B, Llama 3.1 8B |
| Cloud APIs | gpt-oss 20B, Gemini 3.1 Flash-Lite, Nemotron 3.5 30B-A3B, MiniMax M3.1 Flash |

## The data

The data folder holds four tables and a data dictionary; the analysis folder holds every result table in one workbook, the charts, and a summary.

| Table | One row is | Use it for |
|---|---|---|
| Mentions | a brand named in one answer | any question about who gets recommended, by model, persona, stage, country or wording |
| Brands | a final brand | its status (real, renamed, shut down, unverified), who decided it, and company facts |
| Prompts | a question asked | the factors behind each question |
| Models | a model | size, lab and where it ran |

The data dictionary explains every column and which facts are rough.

## Reproduce it

```bash
python -m venv venv && venv/Scripts/activate        # Windows; use venv/bin/activate on Linux or macOS
pip install -r requirements.txt
cp .env.example .env                                 # add your API keys and choose models

python main.py --profile main plan                   # write the to-do list
python main.py --profile main run                    # ask the models (safe to stop and restart)
python main.py --profile main merge                  # combine the channel databases
python main.py --profile main resolve                # group names into brands
python main.py --profile main finalize               # apply the brand decisions
python main.py --profile main enrich-brands          # Wikidata facts and pageviews
python main.py --profile main web-facts              # founded, staff and owner from web search
python main.py --profile main analyze                # run every analysis
python main.py --profile main package                # build the shareable data and results
python -m pytest                                     # run the tests
```

The Kaggle models run in a notebook: export the to-do file, run it on Kaggle, and import the results. Each local or cloud channel keeps its own database so they can run at the same time.

## Limits

- API answers are not what chat apps show, since those add search, memory and a system prompt.
- Staleness is measured against today, not against each model's training date.
- Company facts (founding year, staff, owner) cover the top 200 brands, which is about 93% of mentions; staff counts are rough.
- "No evidence found" does not mean a brand is invented: about a quarter of a random sample of obscure ones turned out to be real.
- Three planned experiments (name swap, fictional brands, web search versus memory) are designed but not yet run.
