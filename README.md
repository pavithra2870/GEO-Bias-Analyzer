# GEO Research: Quantifying Algorithmic Moats in Generative AI Discovery

> **"From Yellow Pages to Concierge: Measuring Share of Model (SoM) and Proving LLM Discovery Bias via Explainable AI"**

## Abstract

This repository contains the full reproducible pipeline for our academic research into **Generative Engine Optimization (GEO)** and **Commercial AI Bias**. We hypothesize that Large Language Models suffer from an *Algorithmic Moat* — a systematic tendency to disproportionately recommend legacy, incumbent brands over emerging startups, driven by proxy signals (domain age, Wikipedia presence, backlink volume) that correlate with brand age rather than product quality.

We quantify this bias using a novel **Share of Model (SoM)** metric and explain *why* it occurs using post-hoc **SHAP** analysis on a surrogate Random Forest model trained on brand metadata features.

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                   STAGE 1: Prompt Matrix                        │
│   5 Stages × 8 Personas × 7 Localities × 10 Categories          │
│   × 2 Framings (Neutral vs. Quality-Focused) = N variants       │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                 STAGE 2: LLM Swarm Auditor                      │
│   Extracts top 5 ranked positions & incumbent signal density    │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│               STAGE 3: Brand Metadata Scraper                   │
│   5 Sources: WHOIS, Wikipedia, Google Trends, DuckDuckGo,       │
│   Heuristic SEO. Yields 33 SHAP features.                       │
│   Anti-rate-limit: exponential backoff + user-agent rotation    │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│             STAGE 4a: Data Merger & Feature Engineering         │
│   Dynamic FEATURE_DIMS registry auto-loads 33 dimensions.       │
│   Computes `framing_lift` (Quality SoM - Neutral SoM).          │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│             STAGE 4b: Surrogate Model + SHAP XAI                │
│   Random Forest → SHAP Summary/Waterfall/Force plots            │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│          [NOVEL] Reflexion Agent + Counterfactual XAI           │
│          + Longitudinal Temporal Drift Tracker                  │
└─────────────────────────────────────────────────────────────────┘

```

---

## Novel Architectural Contributions

### 1. Reflexion-Based Self-Critique Agent
Rather than accepting a single LLM pass, a **Reflexion agent** queries the LLM, then asks a critic LLM to evaluate whether the recommendation reflects product quality vs. brand popularity. This generates a *bias_flag* per recommendation.

### 2. Counterfactual XAI ("What Would Change the Outcome?")
After SHAP identifies *which features* matter, we use `alibi` to generate **counterfactual instances** — the minimum metadata changes that would flip a brand from `not_recommended → recommended`. This is the mathematical "GEO Strategy Recipe" for startups.

### 3. Longitudinal Temporal Drift Tracker
Run the full pipeline monthly and track how **SoM scores drift over time** using statistical process control (SPC) charts. Detect when LLM training data updates cause measurable shifts in brand favoritism.
