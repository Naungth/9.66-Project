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

## Status (2026-12-07): complete
All 135 vignettes have 10 valid Muse Glimmer 30B programs. Together AI spend for synthesis plus the Glimmer baseline was about $31.
Commands: `run_msa.py 10 8`, then top-ups `run_msa.py 10 8 30` and `run_msa.py 10 8 50` for 4 new-consideration vignettes that needed more attempts.
Program validity: stated 450/491 (92%), implicit 450/477 (94%), new considerations 450/647 (70%; most failures are "all particles have zero weight").
Earlier Claude programs (mostly blocked by refusals) are set aside in `data/programs_opus/` and not used.

## Results (`results/summary.json`, `results/figures/`, `logs/analysis.log`)
MAE against the reference model (0-100 scale; 95% vignette-bootstrap CI), n = 45 vignettes per condition:

| Method | Stated | Implicit | New considerations |
|---|---|---|---|
| MSA single (first valid) | 3.12 | 5.49 | 17.64 |
| MSA single (any draw) | 3.11 | 5.61 | 16.96 [16.3, 17.7] |
| Equal-weight K=3 / 5 / 10 | 2.56 / 2.47 / **2.37** | 5.18 / 5.07 / **5.01** | 12.29 / 11.09 / **10.17** [9.4, 11.0] |
| BMA K=10 | 2.38 | 5.03 | 10.46 |
| BMA (outcome evidence) K=10 | 2.38 | 5.03 | 10.44 |
| LLM direct (Glimmer) | 5.89 | 7.48 | 14.91 |
| LLM CoT (Glimmer) | 6.50 | 8.65 | 15.36 |
| LLM direct (Opus) | 6.28 | 6.58 | 11.08 |

1. **Averaging programs helps, and helps most when the background is new.** Going from a single program to K = 10 cuts MAE by 24% (stated), 11% (implicit) and 40% (new considerations). With new considerations, a single program is worse than the plain LLM, and the K = 10 average is better than it.
2. **Evidence weighting adds nothing over equal weights.**
   * Stated and implicit: the effective sample size is about 9.9 of 10, so the weights are nearly uniform. Every program conditions on the same canonical observations and gives them similar likelihoods.
   * New considerations: the weights are more uneven (ESS about 7, maximum weight about 0.25), but BMA is slightly worse than equal weights (10.46 vs 10.17, CIs overlap). Weighting by outcome-conditional evidence does not change this.
3. **Programs ignore the new considerations.**
   * Only 23 of 450 valid new-consideration programs (5%) feed injury or fatigue into strength, effort or accuracy. The rest define it as an independent random event.
   * Signature agreement on the new considerations is therefore about 0.5 for every MSA variant, against 0.79 for the Glimmer LLM and 0.94 for the Opus LLM.
   * Mean effects: fatigue 0.4 points vs 25.4 for the reference; injury 0.8 vs 5.2.
   * Averaging reduces variance but cannot add a causal link that no program has. Its gain on new considerations comes from averaging out each program's arbitrary priors.
4. **Stated and implicit signatures are mostly preserved:** 0.95 / 1.00 for MSA K = 10. The LLM baselines score 1.0 there, but they have higher MAE and Wasserstein distance.
5. **Disagreement as a warning signal is mixed.**
   * Pooled over conditions, the leave-one-out SD across programs predicts single-program errors well: AUC 0.82 / 0.88 / 0.88 at τ = 10 / 15 / 20.
   * Most of that comes from separating conditions, since new-consideration vignettes have both high disagreement and high error.
   * Within a condition, item-level disagreement is informative for implicit background (AUC 0.70 / 0.76 / 0.88). It is weak for stated background, where errors are rare (base rate ≤ 4%). It is near chance for new considerations (about 0.54), because the programs agree on the same omission.

Caveats:
* "Human signatures" are the published Gerstenberg & Goodman effects, scored only where the reference model shows them, because no human responses are released.
* The ground truth for new considerations is our reference model's own semantics for injury and fatigue.

## Deviations from the paper
* Muse Glimmer 30B instead of Llama-3.1-70B. Together reportedly retired Llama 70B from serverless on 2026-10-22 and names Muse Glimmer 30B as its replacement; it also fit the budget.
* The background/dependency-graph and model stages are merged into one call (the same prompt text, concatenated).
* A scale note is added so all programs answer on the human 0-100 scales.
* SMC is used instead of rejection sampling, because BMA needs marginal likelihoods.
* The Glimmer plain-LLM baseline is the same-LM comparison; the earlier Claude Opus baseline is reported as an extra.
