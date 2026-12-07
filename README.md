# Bayesian Averaging over Synthesized Mental Models (MSA + BMA)

Implementation of the 9.66 project proposal *Reasoning Under Uncertainty About the Model*.
It extends the Model Synthesis Architecture (Wong et al., 2025) from one synthesized
WebPPL program per vignette to K programs combined by Bayesian model averaging:

    p(answer | D) = Σ_k w_k p(answer | D, M_k),   w_k ∝ p(D | M_k)   (SMC estimate in WebPPL)

## Layout

| Path | What |
|---|---|
| `external/msa-data/` | Authors' released stimuli, prompts and few-shot examples (`lio-wong/msa-cogsci-2025-data`). No human responses are released. |
| `src/stimuli.py` | Loads 90 Model Olympics vignettes (15 patterns × 3 sports × stated/implicit background) and builds 45 **new-consideration** variants (injury before a match + fatigue / cold hands during a match, E3 format). |
| `reference/reference_model.wppl`, `src/reference.py` | Hand-written Gerstenberg & Goodman-style reference models for tug-of-war, canoe and biathlon (with fixed semantics for injury/fatigue), run by rejection sampling. Output: `results/reference.json`. |
| `src/llm.py` | LLM access, cached on disk in `data/llm_cache/`. Default backend: Together AI with **Meta Muse Glimmer 30B** (`meta-models/Muse-Glimmer-30B`, key `TOGETHER_API_KEY` in `.env`). Anthropic API / `claude` CLI kept as alternatives. |
| `src/msa.py` | MSA pipeline: one shared parse per vignette (authors' parse prompt), then K programs (authors' background/dependency-graph + model prompts; few-shot = other two sports + exam + diving, as in the paper). The LM's own `condition()`s and `return` are replaced by the canonical parse, so all K programs condition on identical D. Each program runs under SMC (`normalizationConstant` = log p(D\|M_k)). For new-consideration vignettes we also compute log p(outcomes \| considerations, M_k) = log Z(all) − log Z(considerations only), so weights are not dominated by arbitrary priors on "was injured". |
| `src/run_msa.py` | Resumable driver: `python src/run_msa.py K WORKERS`. Programs stored in `data/programs/<cond>/<vignette>/attemptNN.json`. |
| `src/baseline_llm.py` | Plain-LLM baseline using the authors' LM-only prompt (5 judgments per query; 3 direct runs + 1 chain-of-thought run per vignette). Output: `results/llm_baseline.json`. |
| `src/analysis.py` | All evaluations and figures (`results/summary.json`, `results/figures/`). |

## Methods compared
* **MSA single**: first valid program (MSA's rule), also averaged over every single draw.
* **Equal-weight K** and **BMA K** for K = 1, 3, 5, 10 (K < 10 averaged over 40 random subsets of the 10 programs).
* **BMA (outcome evidence)**: weights from p(match outcomes \| considerations, M_k).
* **LLM direct / CoT** baselines; **reference model**.

## Evaluation (as proposed)
1. **Agreement with the reference model**: MAE, Pearson r, and binned Wasserstein distance (as in Wong et al.) per condition, with bootstrap CIs over vignettes.
2. **Human signatures** (Gerstenberg & Goodman, 2012): strong vs weak indirect evidence, diverse vs confounded partners, explaining away of upset wins and losses, confounded opponents, round robin. New-consideration signatures: an injury that explains a loss raises the injured athlete's strength estimate; fatigue or cold lowers that match's effort or accuracy. Only signatures the reference model itself shows (≥ 1 point) are scored.
3. **Consistency**: |difference| between answers that are exchangeable by symmetry (confounded partners, symmetric round-robin athletes).
4. **Disagreement as a warning signal**: ROC/AUC of leave-one-out program disagreement (SD of the other 9 programs, per item and per vignette) for predicting single-program errors (|single − reference| > τ, τ ∈ {10, 15, 20}), with vignette-bootstrap CIs.

## Reproduce
```bash
npm install                       # webppl
uv venv .venv && uv pip install --python .venv/bin/python numpy scipy pandas matplotlib scikit-learn
.venv/bin/python src/stimuli.py   # writes data/stimuli.json
.venv/bin/python src/reference.py # reference posteriors (done)
.venv/bin/python src/baseline_llm.py   # LLM baseline (done)
.venv/bin/python src/run_msa.py 10 14  # program synthesis + SMC (resumable)
.venv/bin/python src/analysis.py
```
`tmp/test_analysis.py` checks the analysis code end to end on **simulated** programs (reference + noise). It is a code test only, not a result.

## Status (2026-12-07)
* Done: stimuli (135 vignettes), reference posteriors (135), LLM baseline (540/540, Claude Opus), MSA pipeline, SMC evidence, analysis code (tested).
* Program synthesis now uses **Muse Glimmer 30B** via Together AI. Pilot (4 vignettes, 40 attempts): 78% of programs valid, about $0.015 per call; full run about $28.
* The earlier Claude programs (synthesis there was mostly blocked by `reasoning_extraction` refusals) are set aside in `data/programs_opus/` and are not used.
* Deviations from the paper: Muse Glimmer 30B instead of Llama-3.1-70B. Together reportedly retired Llama 70B from serverless on 2026-10-22 and names Muse Glimmer 30B as its replacement; it also fits the budget. The background/dependency-graph and model stages are merged into one call (the same prompt text, concatenated). A scale note is added so all programs answer on the human 0-100 scales. SMC is used instead of rejection sampling, because BMA needs marginal likelihoods. The plain-LLM baseline was run with Claude Opus, a different LM from MSA's.
