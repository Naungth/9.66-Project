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
| `src/llm.py` | LLM access, cached on disk in `data/llm_cache/`. Backends: Anthropic API, headless `claude` CLI, or any OpenAI-compatible server such as vLLM (`MSA_BACKEND=vllm`). |
| `src/runconfig.py` | Which model a run uses (`MSA_LLM`, `MSA_BACKEND`, ...) and its output folders: the original Opus run keeps `data/programs/` and `results/`; any other model writes `data/programs-<model>/` and `results/<model>/`. |
| `scripts/orcd_llama.sbatch` | One SLURM job on ORCD: serves Llama-3.1-70B-Instruct with vLLM, then runs synthesis, the LLM baseline and the analysis. Resumable. |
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

## Running with Llama-3.1-70B-Instruct (the paper's model)
Opus declined most synthesis prompts (see Status), so the main run uses Llama-3.1-70B-Instruct, the model Wong et al. (2025) used, served locally with vLLM. That removes both the refusal problem and our main deviation from the paper. On ORCD:

```bash
sbatch scripts/orcd_llama.sbatch     # edit the partition line first; see the header for one-time setup
```

Or by hand, with any OpenAI-compatible server already running:

```bash
export MSA_BACKEND=vllm MSA_LLM=llama MSA_VLLM_URL=http://localhost:8000/v1
.venv/bin/python src/run_msa.py 10 16      # -> data/programs-llama/
.venv/bin/python src/baseline_llm.py       # -> results/llama/llm_baseline.json (same model for the baseline)
.venv/bin/python src/analysis.py           # -> results/llama/
```

Sampling uses temperature 1.0 (`MSA_TEMPERATURE`), so the K programs are independent draws. Use `MSA_LLM=llama-8b` on a single GPU to test the pipeline cheaply before the full run.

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

## Status (2026-12-06)
* Done: stimuli (135 vignettes), reference posteriors (135), LLM baseline (540/540 responses), MSA pipeline, SMC evidence, analysis code (tested).
* **Blocked: program synthesis.** The LM (Claude via the `claude` CLI) declines most program-synthesis prompts at input (`stop_reason: refusal`, zero output tokens). This looks like a false positive on the authors' few-shot prompt format. 407 attempts gave 46 valid programs, and no vignette has reached 10. Every program that was returned ran correctly in WebPPL. A refusal is recorded as a failed sample, and we do not reword prompts to avoid it. The run can resume from cache once synthesis is unblocked (see the chat summary for options).
* Deviations from the paper (Opus run only): Claude (Opus) instead of Llama-3.1-70B; the Llama run removes this one. The background/dependency-graph and model stages are merged into one call (the same prompt text, concatenated). A scale note is added so all programs answer on the human 0–100 scales. SMC is used instead of rejection sampling, because BMA needs marginal likelihoods.
