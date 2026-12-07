"""Which LLM a run uses, and where its outputs go.

Set once per run with environment variables (no code changes needed):

    MSA_BACKEND      api (Anthropic API, default) | cli (`claude` CLI) | vllm (OpenAI-compatible server)
    MSA_LLM          opus | sonnet | haiku | llama (= Llama-3.1-70B-Instruct) | any full model id
    MSA_VLLM_URL     base URL of the OpenAI-compatible server (default http://localhost:8000/v1)
    MSA_TEMPERATURE  sampling temperature for the vllm backend (default 1.0, the Anthropic API default)
    MSA_MAX_TOKENS   max output tokens for the vllm backend (default 8192)

Outputs of the original Claude Opus run stay where they were (data/programs, results/).
Any other model writes to its own folders, so runs never mix and the old refusal
records are not reused as failed samples of the new model:

    data/programs-<tag>/<condition>/<vignette>/attemptNN.json
    results/<tag>/llm_baseline.json, summary.json, figures/
"""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BACKEND = os.environ.get("MSA_BACKEND", "api")
MODEL = os.environ.get("MSA_LLM", "opus")

MODEL_IDS = {
    "opus": "claude-opus-5-5",
    "sonnet": "claude-sonnet-5-5",
    "haiku": "claude-haiku-5-5",
    "llama": "meta-llama/Llama-3.1-70B-Instruct",
    "llama-8b": "meta-llama/Llama-3.1-8B-Instruct",   # for cheap pipeline tests only
}
DEFAULT_MODEL = "opus"   # the original run; keeps its original output folders


def model_id(model: str = MODEL) -> str:
    return MODEL_IDS.get(model, model)


def run_tag(model: str = MODEL) -> str:
    """'' for the original Opus run, otherwise a filesystem-safe name for the model."""
    if model == DEFAULT_MODEL:
        return ""
    return re.sub(r"[^A-Za-z0-9.-]+", "-", model).strip("-").lower()


def programs_dir(model: str = MODEL) -> Path:
    tag = run_tag(model)
    return ROOT / "data" / ("programs" if not tag else f"programs-{tag}")


def results_dir(model: str = MODEL) -> Path:
    tag = run_tag(model)
    d = ROOT / "results" if not tag else ROOT / "results" / tag
    d.mkdir(parents=True, exist_ok=True)
    return d
