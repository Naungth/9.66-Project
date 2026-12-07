"""Thin LLM wrapper with an on-disk cache. Backends: Together AI (open-weight models,
OpenAI-compatible chat API), the Anthropic API, or the headless `claude` CLI.

Every call is keyed by (model, system, prompt, tag); `tag` lets us draw several
independent samples for the same prompt (e.g. program k of K).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "llm_cache"
CACHE.mkdir(parents=True, exist_ok=True)
DEFAULT_MODEL = os.environ.get("MSA_LLM", "glimmer")
API_MODEL = {"opus": "claude-opus-5-5", "sonnet": "claude-sonnet-5-5", "haiku": "claude-haiku-5-5"}
TOGETHER_MODEL = {"glimmer": "meta-models/Muse-Glimmer-30B",
                  "llama31-70b": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"}
TOGETHER_URL = "https://api.together.xyz/v1/chat/completions"


def _env(name):
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith(name + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get(name)


def _api_key():
    return _env("ANTHROPIC_API_KEY")


_TOGETHER_KEY = _env("TOGETHER_API_KEY")
_KEY = _api_key()
_client = None
if _KEY and os.environ.get("MSA_BACKEND", "api") == "api":
    import anthropic
    _client = anthropic.Anthropic(api_key=_KEY, max_retries=4, timeout=900)


def _call_api(prompt, system, model):
    kw = dict(model=API_MODEL.get(model, model), max_tokens=12000,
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


def _call_together(prompt, system, model):
    import urllib.request
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = json.dumps(dict(model=TOGETHER_MODEL[model], messages=msgs, max_tokens=12000,
                           temperature=1.0)).encode()
    req = urllib.request.Request(TOGETHER_URL, data=body, headers={
        "Authorization": f"Bearer {_TOGETHER_KEY}", "Content-Type": "application/json",
        "User-Agent": "msa-bma"})
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)
    ch = out["choices"][0]
    text = ch["message"].get("content") or ""
    if not text:
        raise RuntimeError(f"empty response (finish_reason={ch.get('finish_reason')})")
    u = out.get("usage", {})
    return text, dict(input_tokens=u.get("prompt_tokens"), output_tokens=u.get("completion_tokens"),
                      finish_reason=ch.get("finish_reason")), "together"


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
    call = None
    if model in TOGETHER_MODEL:
        call = _call_together
    elif _client is not None:
        call = _call_api
    if call is not None:
        last = None
        for attempt in range(retries):
            try:
                t0 = time.time()
                text, usage, backend = call(prompt, system, model)
                path.write_text(json.dumps(dict(model=model, tag=tag, text=text, usage=usage,
                                                backend=backend, ms=int(1000 * (time.time() - t0)))))
                return text
            except Refusal:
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
