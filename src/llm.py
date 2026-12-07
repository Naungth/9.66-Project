"""Thin LLM wrapper around the headless `claude` CLI, with an on-disk cache.

Every call is keyed by (model, system, prompt, tag); `tag` lets us draw several
independent samples for the same prompt (e.g. program k of K).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import runconfig

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "llm_cache"
CACHE.mkdir(parents=True, exist_ok=True)
DEFAULT_MODEL = runconfig.MODEL
BACKEND = runconfig.BACKEND


def _api_key():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith("ANTHROPIC_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("ANTHROPIC_API_KEY")


_KEY = _api_key()
_client = None
if _KEY and BACKEND == "api":
    import anthropic
    _client = anthropic.Anthropic(api_key=_KEY, max_retries=4, timeout=900)


def _call_api(prompt, system, model):
    kw = dict(model=runconfig.model_id(model), max_tokens=12000,
              messages=[{"role": "user", "content": prompt}])
    if system:
        kw["system"] = system
    r = _client.messages.create(**kw)
    if r.stop_reason == "refusal":
        raise Refusal("refusal")
    text = "".join(b.text for b in r.content if b.type == "text")
    if not text:
        raise RuntimeError(f"empty response (stop_reason={r.stop_reason})")
    return text, dict(input_tokens=r.usage.input_tokens, output_tokens=r.usage.output_tokens), "api"


VLLM_URL = os.environ.get("MSA_VLLM_URL", "http://localhost:8000/v1").rstrip("/")
VLLM_TEMPERATURE = float(os.environ.get("MSA_TEMPERATURE", "1.0"))
VLLM_MAX_TOKENS = int(os.environ.get("MSA_MAX_TOKENS", "8192"))


class ConfigError(RuntimeError):
    """The server rejected the request itself (e.g. prompt longer than --max-model-len).
    Not retried: fix the server settings, then rerun (everything resumes from cache)."""


def _call_vllm(prompt, system, model):
    """Chat completion against an OpenAI-compatible server (vLLM: `vllm serve <model>`)."""
    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
    body = json.dumps(dict(model=runconfig.model_id(model), messages=messages,
                           temperature=VLLM_TEMPERATURE, max_tokens=VLLM_MAX_TOKENS)).encode()
    req = urllib.request.Request(f"{VLLM_URL}/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:800]
        if 400 <= e.code < 500:
            raise ConfigError(f"vLLM server rejected the request ({e.code}): {detail}") from e
        raise RuntimeError(f"vLLM server error ({e.code}): {detail}") from e
    choice = out["choices"][0]
    text = choice["message"].get("content") or ""
    if not text:
        raise RuntimeError(f"empty response (finish_reason={choice.get('finish_reason')})")
    usage = out.get("usage") or {}
    return text, dict(input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                      finish_reason=choice.get("finish_reason")), "vllm"


class Refusal(RuntimeError):
    """The model declined at input (stop_reason == 'refusal'); retrying the same prompt is futile."""


def _key(model, system, prompt, tag):
    h = hashlib.sha256(json.dumps([model, system, prompt, tag]).encode()).hexdigest()[:24]
    return CACHE / f"{h}.json"


def complete(prompt: str, system: str = "", model: str = DEFAULT_MODEL, tag: str = "",
             timeout: float = 600, retries: int = 6) -> str:
    path = _key(model, system, prompt, tag)
    if path.exists():
        return json.loads(path.read_text())["text"]
    if _client is not None or BACKEND == "vllm":
        call = _call_vllm if BACKEND == "vllm" else _call_api
        last = None
        for attempt in range(retries):
            try:
                t0 = time.time()
                text, usage, backend = call(prompt, system, model)
                path.write_text(json.dumps(dict(model=model, tag=tag, text=text, usage=usage,
                                                backend=backend, ms=int(1000 * (time.time() - t0)))))
                return text
            except (Refusal, ConfigError):
                raise
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(15 * (attempt + 1))
        raise RuntimeError(f"LLM call failed: {last}")
    cmd = ["claude", "-p", "--model", model, "--tools", "", "--output-format", "json",
           "--no-session-persistence", "--strict-mcp-config", "--setting-sources", ""]
    if system:
        cmd += ["--system-prompt", system]
    last = None
    for attempt in range(retries):
        try:
            p = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                               timeout=timeout, cwd=str(ROOT / "tmp"))
            out = json.loads(p.stdout)
            if out.get("stop_reason") == "refusal":
                raise Refusal("refusal")
            if out.get("is_error") or not out.get("result"):
                raise RuntimeError(str(out)[:500])
            text = out["result"]
            path.write_text(json.dumps(dict(model=model, tag=tag, text=text,
                                            usage=out.get("usage"), cost=out.get("total_cost_usd"),
                                            ms=out.get("duration_ms"))))
            return text
        except Refusal:
            raise
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"LLM call failed: {last}")
