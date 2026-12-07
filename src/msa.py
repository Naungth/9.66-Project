"""Model Synthesis Architecture (Wong et al., 2025) extended to K sampled programs.

Pipeline per vignette:
  1. parse   : one LM translation of conditions/queries into WebPPL expressions
               (authors' generate-parsing prompt). Shared by all K programs, so every
               candidate model conditions on the same observations D and answers the same
               queries; this is what makes marginal likelihoods comparable.
  2. program : K samples of (informal background + concept trace + WebPPL model), using the
               authors' background/dependency-graph and model-generation prompts, with
               shuffled few-shot examples from the other two sports + exam + diving.
  3. assemble: strip the program's own condition()/return statements, inject the canonical
               parse, and run SMC in WebPPL to get the posterior over answers and
               log p(D | M_k) (normalizationConstant).
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import llm
import runconfig
import stimuli
import wppl

ROOT = Path(__file__).resolve().parents[1]
MSA = ROOT / "external" / "msa-data"
PROMPTS = MSA / "msa-frame-prompts"
EX = MSA / "example-scenarios"
GEN = runconfig.programs_dir()   # data/programs for the original Opus run, data/programs-<model> otherwise
SYSTEM = (PROMPTS / "generate-system-prompt.txt").read_text()

EXAMPLE_FILE = {"tug-of-war": "tug-of-war", "canoe": "canoe-racing", "biathlon": "biathlon"}

SCALE_NOTE = """
Answer scales (these are the scales people answered on): intrinsic strength rank queries return a number from 0 to 100 (how many of 100 random athletes this athlete is stronger than); effort and shooting-accuracy queries return a percentage from 0 to 100; who_would_win_by_how_much returns a number from 0 to 100, where 0 means Team 1 would definitely win by a lot, 50 means an even match, and 100 means Team 2 would definitely win by a lot (e.g., 100 times the probability that Team 2 wins)."""


# --------------------------------------------------------------------------- examples
def _examples(sc: stimuli.Scenario) -> list[str]:
    """Other two sports + exam + diving (as in the paper). Novel uses the Exp. 3 examples."""
    others = [s for s in EXAMPLE_FILE if s != sc.sport]
    d = "e3" if sc.condition == "novel" else "e1-e2"
    files = [EX / d / f"{EXAMPLE_FILE[s]}.txt" for s in others]
    files += [EX / d / "diving.txt", EX / "e1-e2" / "exam.txt"]
    texts = []
    for f in files:
        t = f.read_text()
        t = re.sub(r"\nvar posterior = Infer\(.*?\);\s*\nviz\(posterior\);", "", t)
        texts.append(t.strip())
    return texts


def _upto(text: str, tag: str) -> str:
    i = text.index(tag)
    return text[: i + len(tag)]


# --------------------------------------------------------------------------- parse
def balanced(s: str, start: int) -> int:
    """Index just past the parenthesis matching the '(' at s[start]."""
    depth, i, q = 0, start, None
    while i < len(s):
        c = s[i]
        if q:
            if c == "\\":
                i += 1
            elif c == q:
                q = None
        elif c in "'\"`":
            q = c
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise ValueError("unbalanced")


def extract_parse(text: str, sc: stimuli.Scenario) -> dict:
    m = re.search(r"<START_LANGUAGE_TO_WEBPPL_CODE>(.*?)<END_LANGUAGE_TO_WEBPPL_CODE>", text, re.S)
    if not m:
        raise ValueError("no parse block")
    block = m.group(1)
    cond_part, _, query_part = block.partition("// QUERIES")
    if not query_part:
        cond_part, _, query_part = block.partition("Query 1:")
        query_part = "Query 1:" + query_part
    conds = []
    for mm in re.finditer(r"condition\(", cond_part):
        conds.append(cond_part[mm.start(): balanced(cond_part, mm.start() + len("condition"))])
    if len(conds) != len(sc.conditions):
        raise ValueError(f"expected {len(sc.conditions)} conditions, got {len(conds)}")
    queries = []
    for i in range(1, len(sc.queries) + 1):
        mm = re.search(rf"Query {i}:[^\n]*\n(.*?)(?=\n\s*(?://\s*)?Query {i + 1}:|\Z)", query_part, re.S)
        if not mm:
            raise ValueError(f"query {i} missing")
        expr = "\n".join(l for l in mm.group(1).splitlines()
                         if l.strip() and not l.strip().startswith("//")).strip().rstrip(";")
        if not expr or "(" not in expr:
            raise ValueError(f"query {i} empty")
        queries.append(expr)
    # Which conditions are observed match outcomes (vs. new considerations)?
    kinds = ["outcome" if stimuli.OUTCOME_RE.match(c) else "consideration" for c in sc.conditions]
    return dict(text=m.group(0), conditions=conds, queries=queries, kinds=kinds)


def get_parse(sc: stimuli.Scenario, max_tries: int = 4) -> dict:
    path = GEN / sc.id / "parse.json"
    if path.exists():
        return json.loads(path.read_text())
    tmpl = (PROMPTS / "generate-parsing.txt").read_text()
    for t in range(max_tries):
        rng = random.Random(f"parse{t}{sc.id}")
        ex = [_upto(e, "<END_LANGUAGE_TO_WEBPPL_CODE>") for e in _examples(sc)]
        rng.shuffle(ex)
        prompt = (tmpl.replace("<SHUFFLED EXAMPLES OF SCENARIOS AND START_LANGUAGE_TO_WEBPPL_CODE DELIMITED BLOCK INJECTED HERE>", "\n\n".join(ex))
                  .replace("<SCENARIO_INJECTED_HERE>", f"<START_SCENARIO>\n{sc.text}\n<END_SCENARIO>"))
        try:
            out = extract_parse(llm.complete(prompt, SYSTEM, tag=f"parse{t}"), sc)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out, indent=1))
            return out
        except ValueError as e:
            print("parse retry", sc.id, e, flush=True)
    raise RuntimeError(f"parse failed for {sc.id}")


# --------------------------------------------------------------------------- program
def program_prompt(sc: stimuli.Scenario, parse: dict, k: int, n_examples: int = 4) -> str:
    rng = random.Random(f"prog{k}{sc.id}" + ("" if n_examples == 4 else f"n{n_examples}"))
    ex = _examples(sc)
    rng.shuffle(ex)
    ex = ex[:n_examples]
    bg = (PROMPTS / "generate-informal-background-knowledge-and-dependency-graph.txt").read_text()
    bg_instr = bg.split("Now, let's consider a new example.")[1].split("Here is the scenario")[0].strip()
    model_instr = (PROMPTS / "generate-model.txt").read_text()
    model_instr = model_instr.split("Now, let's consider a new example.")[1].split("<SCENARIO, PARSE")[0].strip()
    head = (PROMPTS / "generate-model.txt").read_text().split("<SHUFFLED")[0]
    return (head + "\n\n".join(ex) + "\n\nNow, let's consider a new example.\n\n"
            + "STEP 1. " + bg_instr + "\n\nSTEP 2. After the scratchpad, " + model_instr
            + "\n" + SCALE_NOTE
            + f"\n\nHere is the scenario, as well as a parse of the scenario conditions and questions. Functions called in the parse MUST appear in the concept trace and be defined in the model!\n<START_SCENARIO>\n{sc.text}\n<END_SCENARIO>\n\n{parse['text']}\n")


def extract_model(text: str) -> str:
    m = re.search(r"<START_WEBPPL_MODEL>(.*?)(<END_WEBPPL_MODEL>|\Z)", text, re.S)
    if not m:
        raise ValueError("no model block")
    code = m.group(1).replace("```javascript", "").replace("```", "")
    return code.strip()


def assemble(code: str, parse: dict) -> str:
    """Strip LM-written condition()s, final return and Infer; inject the canonical parse."""
    code = re.split(r"\n\s*(?:var\s+\w+\s*=\s*)?Infer\(", code)[0]
    # remove all condition(...) statements
    out, i = [], 0
    for mm in re.finditer(r"\bcondition\(", code):
        if mm.start() < i:
            continue
        end = balanced(code, mm.start() + len("condition"))
        out.append(code[i: mm.start()])
        if end < len(code) and code[end] == ";":
            end += 1
        i = end
    out.append(code[i:])
    code = "".join(out)
    # model must be `var model = function() { ... }`; find final `return {` inside it
    if not re.search(r"var\s+model\s*=\s*function\s*\(\s*\)", code):
        raise ValueError("no `var model = function()`")
    r = code.rfind("return {")
    if r < 0:
        r = code.rfind("return{")
    if r < 0:
        raise ValueError("no final return")
    end = balanced(code, code.index("{", r))
    if end < len(code) and code[end] == ";":
        end += 1
    lines = []
    for c, kind in zip(parse["conditions"], parse["kinds"]):
        flag = "__USE_OUTCOMES" if kind == "outcome" else "__USE_CONSIDERATIONS"
        lines.append(f"    condition({flag} ? ({c[len('condition('):-1]}) : true);")
    ret = "    return {" + ", ".join(f"query{j + 1}: {q}" for j, q in enumerate(parse["queries"])) + "};"
    return code[:r] + "\n".join(lines) + "\n" + ret + code[end:]


HARNESS = """
var __run = function(useOutcomes, useConsiderations, particles) {
  __USE_OUTCOMES = useOutcomes; __USE_CONSIDERATIONS = useConsiderations;
  return Infer({method: 'SMC', particles: particles, rejuvSteps: __REJUV}, model);
};
var __d = __run(true, true, __PARTICLES);
var __support = __d.support();
var __probs = map(function(s) { return Math.exp(__d.score(s)); }, __support);
var __keys = _.keys(__support[0]);
var __dc = __HAS_CONS ? __run(false, true, __PARTICLES) : {normalizationConstant: 0};
console.log('__RESULT__' + JSON.stringify({
  logZ: __d.normalizationConstant, logZcons: __dc.normalizationConstant,
  n_unique: __support.length, probs: __probs,
  values: _.fromPairs(map(function(k) { return [k, map(function(s) { return s[k]; }, __support)]; }, __keys))}));
"""


def runnable(assembled: str, has_cons: bool, particles: int, rejuv: int) -> str:
    # WebPPL forbids reassigning `var`s, so the flags are globals set via a JS object.
    pre = ("var __FLAGS = {o: true, c: true};\n")
    body = assembled.replace("__USE_OUTCOMES ?", "__FLAGS.o ?").replace("__USE_CONSIDERATIONS ?", "__FLAGS.c ?")
    h = (HARNESS.replace("__USE_OUTCOMES = useOutcomes; __USE_CONSIDERATIONS = useConsiderations;",
                         "_.assign(__FLAGS, {o: useOutcomes, c: useConsiderations});")
         .replace("__PARTICLES", str(particles)).replace("__REJUV", str(rejuv))
         .replace("__HAS_CONS", "true" if has_cons else "false"))
    return pre + HELPERS + body + "\n" + h


HELPERS = """
var argMax = function(f, ar){ return maxWith(f, ar)[0] };
var argMin = function(f, ar){ return minWith(f, ar)[0] };
var mean = function(ar){ return sum(ar) / ar.length };
var geometric = function(p) { return flip(p) ? 1 + geometric(p) : 1 };
var any_previous_time_inclusive = function(e , current_t) { return any(function(x) {return x}, mapN(e, current_t)) };
var any_previous_time_exclusive = function(e , current_t) { return any(function(x) {return x}, mapN(e, current_t - 1)) };
"""


def normalise_answers(values: dict, sc: stimuli.Scenario) -> dict:
    """Coerce answers onto the 0-100 response scale; raise if impossible."""
    out = {}
    for q in sc.queries:
        k = f"query{q.idx}"
        v = values.get(k)
        if v is None:
            raise ValueError(f"{k} missing")
        arr = []
        for x in v:
            if isinstance(x, bool):
                x = 100.0 * x
            if not isinstance(x, (int, float)) or not math.isfinite(x):
                raise ValueError(f"{k} non-numeric: {str(x)[:80]}")
            arr.append(float(x))
        lo, hi = min(arr), max(arr)
        if hi <= 1.0 and lo >= 0.0 and (q.kind != "rank" or hi < 1.0 + 1e-9):
            arr = [100 * x for x in arr]       # fractions -> percent
        elif q.kind == "rank" and hi <= 99 and lo >= 0:
            arr = [x * 100 / 99 for x in arr]  # count of 99 others -> 0-100
        lo, hi = min(arr), max(arr)
        if lo < -1e-6 or hi > 100 + 1e-6:
            raise ValueError(f"{k} out of range [{lo:.2f}, {hi:.2f}]")
        out[k] = arr
    return out


def run_program(sc: stimuli.Scenario, parse: dict, code: str, particles: int = 1000,
                rejuv: int = 0, timeout: float = 240) -> dict:
    assembled = assemble(code, parse)
    has_cons = any(k == "consideration" for k in parse["kinds"])
    res = wppl.run(runnable(assembled, has_cons, particles, rejuv), timeout=timeout, seed=7)
    if not math.isfinite(res["logZ"]):
        raise ValueError("logZ = -inf (no particle satisfied the observations)")
    vals = normalise_answers(res["values"], sc)
    summ = wppl.summarise(dict(probs=res["probs"], values=vals))
    return dict(logZ=res["logZ"], logZcons=res["logZcons"] if has_cons else 0.0,
                n_unique=res["n_unique"], answers=summ)


def sample_program(sc: stimuli.Scenario, parse: dict, k: int, attempt: int) -> tuple[str, dict]:
    """Sample one program (one LM call). A refusal or a reply without a model is simply a
    failed sample; the next attempt is a fresh, independent draw."""
    text = llm.complete(program_prompt(sc, parse, k), SYSTEM, tag=f"prog{k}-a{attempt}")
    if "<START_WEBPPL_MODEL>" not in text and "var model" not in text:
        raise llm.Refusal("declined (no model in reply)")
    return extract_model(text), dict(n_examples=4)


def synthesize(sc: stimuli.Scenario, K: int = 10, max_attempts: int = 30, log=print) -> list[dict]:
    """Draw program samples until K valid ones exist (MSA validity = runs & returns answers).

    Programs are stored in order of sampling; program 0 is MSA's 'first valid program'.
    """
    d = GEN / sc.id
    d.mkdir(parents=True, exist_ok=True)
    parse = get_parse(sc)
    valid = []
    for a in range(max_attempts):
        f = d / f"attempt{a:02d}.json"
        if f.exists():
            rec = json.loads(f.read_text())
        else:
            rec = dict(attempt=a)
            try:
                rec["code"], rec["meta"] = sample_program(sc, parse, a, 0)
            except ValueError as e:      # LM answered without a model block
                rec["code"] = None
                rec["valid"], rec["error"] = False, f"extract: {e}"
            except llm.Refusal as e:
                rec["code"] = None
                rec["valid"], rec["error"] = False, f"refusal: {e}"
            # (LLM transport failures propagate: nothing is recorded, rerun resumes here)
            if rec.get("code"):
              try:
                try:
                    rec["result"] = run_program(sc, parse, rec["code"])
                except (ValueError, wppl.WebPPLError) as e:
                    msg = str(e)
                    if "logZ = -inf" in msg or "timeout" in msg or "zero weight" in msg:   # retry harder before rejecting
                        rec["result"] = run_program(sc, parse, rec["code"], particles=5000, timeout=480)
                    else:
                        raise
                rec["valid"] = True
              except Exception as e:  # noqa: BLE001
                rec["valid"] = False
                rec["error"] = str(e)[:1500]
            f.write_text(json.dumps(rec))
            log(f"{sc.id.split('/')[0]}/{sc.sport}/{sc.pattern} attempt {a}: "
                f"{'ok logZ=%.2f' % rec['result']['logZ'] if rec['valid'] else 'INVALID ' + rec['error'][:120]}")
        if rec["valid"]:
            valid.append(rec)
        if len(valid) >= K:
            break
    return valid
