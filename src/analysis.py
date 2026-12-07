"""Analysis: single program vs equal-weight vs evidence-weighted (BMA) averaging,
human-signature tests, consistency, and disagreement-as-warning ROC analysis."""
from __future__ import annotations

import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, wasserstein_distance
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).parent))
import stimuli

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
CONDS = ["explicit", "implicit", "novel"]
COND_LABEL = {"explicit": "Background stated", "implicit": "Background implicit", "novel": "New considerations"}
KS = [1, 3, 5, 10]
N_SUBSETS = 40
RNG = np.random.default_rng(0)
QKEYS = [f"query{i}" for i in range(1, 9)]


# ============================================================================ loading
def load():
    scs = stimuli.by_id()
    ref = json.load(open(RES / "reference.json"))
    progs = {}
    for sid in scs:
        d = ROOT / "data" / "programs" / sid
        recs = []
        for f in sorted(d.glob("attempt*.json")):
            r = json.loads(f.read_text())
            if r.get("valid"):
                recs.append(r)
        progs[sid] = recs
    # same-LM baseline (Muse Glimmer) is primary; the earlier Claude Opus baseline is kept as an extra
    base = {}
    for fname, suffix in [("llm_baseline_glimmer.json", ""), ("llm_baseline.json", " (Opus)")]:
        if (RES / fname).exists():
            base[suffix] = json.load(open(RES / fname))
    return scs, ref, progs, base


def program_arrays(recs, K=10):
    """means (k,8), samples (k,8,200), logZ (k,), logZcond (k,)"""
    recs = recs[:K]
    m = np.array([[r["result"]["answers"][q]["mean"] for q in QKEYS] for r in recs])
    s = np.array([[r["result"]["answers"][q]["samples"] for q in QKEYS] for r in recs])
    lz = np.array([r["result"]["logZ"] for r in recs])
    lzc = np.array([r["result"]["logZ"] - r["result"]["logZcons"] for r in recs])
    return m, s, lz, lzc


def weights(kind, lz, lzc):
    if kind == "equal":
        w = np.ones_like(lz)
    else:
        x = lz if kind == "bma" else lzc
        w = np.exp(x - x.max())
    return w / w.sum()


def mixture_samples(samples, w, n=400):
    """samples (k,8,S) -> (8,n) draws from the weighted mixture."""
    k, Q, S = samples.shape
    comp = RNG.choice(k, size=n, p=w)
    idx = RNG.integers(0, S, size=n)
    return samples[comp, :, idx].T


# ============================================================================ predictions
def method_predictions(scs, ref, progs, base):
    """Return {method: {sid: {"mean": (8,), "samples": (8,n)}}} plus per-subset variants.

    For K < 10 we average metrics over random K-subsets of the 10 programs, so each
    method maps to a list of predictions (one per subset)."""
    preds = defaultdict(lambda: defaultdict(list))
    for sid, recs in progs.items():
        if len(recs) < 10:
            continue
        m, s, lz, lzc = program_arrays(recs, 10)
        # single programs: MSA keeps the first valid program; we also evaluate every draw
        preds["MSA single (first valid)"][sid].append(dict(mean=m[0], samples=s[0]))
        for k in range(10):
            preds["MSA single (any draw)"][sid].append(dict(mean=m[k], samples=s[k]))
        for K in KS[1:]:
            subsets = [tuple(range(10))] if K == 10 else [
                tuple(sorted(RNG.choice(10, K, replace=False))) for _ in range(N_SUBSETS)]
            for sub in subsets:
                sub = list(sub)
                for kind, name in [("equal", "Equal-weight"), ("bma", "BMA"), ("bma_cond", "BMA (outcome evidence)")]:
                    w = weights(kind, lz[sub], lzc[sub])
                    preds[f"{name} K={K}"][sid].append(
                        dict(mean=w @ m[sub], samples=mixture_samples(s[sub], w), w=w))
    for suffix, bres in base.items():
      for sid, d in bres.items():
        for mode, label in [("direct", "LLM direct" + suffix), ("cot", "LLM CoT" + suffix)]:
            runs = [v for k, v in d.items() if k.startswith(mode) and v]
            if not runs:
                continue
            samp = np.array([[r[q][:5] + [r[q][-1]] * (5 - len(r[q][:5])) for q in QKEYS] for r in runs])
            samp = samp.transpose(1, 0, 2).reshape(8, -1)
            preds[label][sid].append(dict(mean=samp.mean(1), samples=samp))
    for sid, r in ref.items():
        preds["Reference model"][sid].append(dict(
            mean=np.array([r[q]["mean"] for q in QKEYS]), samples=np.array([r[q]["samples"] for q in QKEYS])))
    return preds


# ============================================================================ metrics
def ref_arrays(ref, sid):
    return (np.array([ref[sid][q]["mean"] for q in QKEYS]),
            np.array([ref[sid][q]["samples"] for q in QKEYS]))


def wd_binned(a, b, bins=10):
    edges = np.linspace(0, 100, bins + 1)
    ha = np.histogram(np.clip(a, 0, 100), edges)[0].astype(float)
    hb = np.histogram(np.clip(b, 0, 100), edges)[0].astype(float)
    c = (edges[:-1] + edges[1:]) / 2
    return wasserstein_distance(c, c, ha / ha.sum(), hb / hb.sum())


def agreement(preds, ref, sids):
    """Mean over prediction variants of (MAE, r, WD) against the reference model."""
    out = {}
    for meth, d in preds.items():
        if meth == "Reference model":
            continue
        ss = [s for s in sids if s in d]
        if len(ss) < len(sids):
            continue
        nvar = min(len(d[s]) for s in ss)
        maes, rs, wds = [], [], []
        per_scen = np.zeros((nvar, len(ss)))
        for v in range(nvar):
            pm = np.concatenate([d[s][v]["mean"] for s in ss])
            rm = np.concatenate([ref_arrays(ref, s)[0] for s in ss])
            maes.append(np.mean(np.abs(pm - rm)))
            rs.append(pearsonr(pm, rm)[0])
            wd = [np.mean([wd_binned(d[s][v]["samples"][q], ref_arrays(ref, s)[1][q]) for q in range(8)]) for s in ss]
            wds.append(np.mean(wd))
            per_scen[v] = [np.mean(np.abs(d[s][v]["mean"] - ref_arrays(ref, s)[0])) for s in ss]
        # bootstrap CI over scenarios of the variant-averaged per-scenario MAE
        ps = per_scen.mean(0)
        boot = [np.mean(RNG.choice(ps, len(ps))) for _ in range(1000)]
        out[meth] = dict(MAE=float(np.mean(maes)), MAE_lo=float(np.percentile(boot, 2.5)),
                         MAE_hi=float(np.percentile(boot, 97.5)), r=float(np.mean(rs)),
                         WD=float(np.mean(wds)), n=len(ss), per_scenario=ps.tolist())
    return out


# ---------------------------------------------------------------------------- signatures
def sid_for(scs, cond, sport, pattern):
    for s in scs.values():
        if s.condition == cond and s.sport == sport and s.pattern == pattern:
            return s.id
    raise KeyError((cond, sport, pattern))


def named_signatures(scs):
    """Pre-specified human signatures (Gerstenberg & Goodman, 2012; Wong et al., 2025).

    Each is (name, cond, [(sid, qidx, +1/-1), ...]) meaning sum(sign * answer) > 0."""
    sigs = []
    for cond in ["explicit", "implicit"]:   # with new considerations these can legitimately change
        for sport in ["tug-of-war", "canoe", "biathlon"]:
            S = lambda p: sid_for(scs, cond, sport, p)
            sigs += [
                ("Strong > weak indirect evidence", cond,
                 [(S("strong-indirect-13"), 0, 1), (S("weak-indirect-15"), 0, -1)]),
                ("Strong > weak indirect evidence (losses)", cond,
                 [(S("weak-indirect-16"), 0, 1), (S("strong-indirect-14"), 0, -1)]),
                ("Diverse partners > confounded partner", cond,
                 [(S("diverse-17"), 0, 1), (S("confounded-partner-9"), 0, -1)]),
                ("Explaining away: upset loss -> low effort/accuracy", cond,
                 [(S("explain-away-11"), 5, 1), (S("explain-away-11"), 3, -1)]),
                ("Explaining away: upset win -> high effort/accuracy", cond,
                 [(S("explain-away-11b"), 3, 1), (S("explain-away-11b"), 5, -1)]),
                ("Confounded opponent: winner strong, opponent weak", cond,
                 [(S("confounded-opponent-11"), 0, 1), (S("confounded-opponent-11"), 2, -1)]),
                ("Round robin: undefeated strongest", cond,
                 [(S("round-robin-19"), 0, 1), (S("round-robin-19"), 1, -1)]),
            ]
    # new-consideration shifts relative to the same vignette without them
    for s in scs.values():
        if s.condition != "novel":
            continue
        b = s.id.replace("novel/", "implicit/").replace("_novel_", "_implicit_")
        c = s.considerations[0]
        o = [o for o in s.outcomes if o["match"] == c["match"]][0]
        lost = (c["athlete"] in o["team1"]) != o["team1_won"]
        if lost:  # injury explains away the loss -> higher strength estimate
            sigs.append(("Injury explains away a loss: injured athlete rated stronger", "novel", [(s.id, 0, 1), (b, 0, -1)]))
        sigs.append(("Fatigue/cold lowers that match's effort/accuracy", "novel", [(b, 5, 1), (s.id, 5, -1)]))
    return sigs


def signature_scores(preds, ref, scs, min_ref_effect=1.0):
    # keep only signatures the reference (normative) model itself shows clearly
    rmean = lambda sid, q: ref[sid][QKEYS[q]]["mean"]
    sigs = [sg for sg in named_signatures(scs)
            if sum(w * rmean(sid, q) for sid, q, w in sg[2]) >= min_ref_effect]
    out = defaultdict(lambda: defaultdict(list))   # meth -> cond -> [0/1]
    detail = defaultdict(lambda: defaultdict(list))
    for meth, d in preds.items():
        for name, cond, terms in sigs:
            if not all(t[0] in d for t in terms):
                continue
            nvar = min(len(d[t[0]]) for t in terms)
            vals = [sum(sg * d[sid][v]["mean"][q] for sid, q, sg in terms) for v in range(nvar)]
            ok = float(np.mean([x > 0 for x in vals]))
            out[meth][cond].append(ok)
            detail[meth][(cond, name)].append(ok)
    return out, detail


def general_sign_agreement(preds, ref, sids, thresh=5.0):
    """All within-scenario pairwise contrasts of same-kind queries (+ win queries vs 50) where
    the reference shows a clear (>= thresh) difference: share with the same sign."""
    pairs = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]
    out = {}
    for meth, d in preds.items():
        if not all(s in d for s in sids):
            continue
        accs = []
        nvar = min(len(d[s]) for s in sids)
        for v in range(nvar):
            hits = []
            for s in sids:
                rm = ref_arrays(ref, s)[0]
                pm = d[s][v]["mean"]
                for a, b in pairs:
                    if abs(rm[a] - rm[b]) >= thresh:
                        hits.append(np.sign(pm[a] - pm[b]) == np.sign(rm[a] - rm[b]))
                for q in (6, 7):
                    if abs(rm[q] - 50) >= thresh:
                        hits.append(np.sign(pm[q] - 50) == np.sign(rm[q] - 50))
            accs.append(np.mean(hits))
        out[meth] = float(np.mean(accs))
    return out


# ---------------------------------------------------------------------------- consistency
EXCHANGEABLE = {  # pattern -> query index pairs that should be equal by symmetry
    "confounded-partner-9": [(0, 1), (3, 4)], "confounded-partner-10": [(0, 1), (3, 4)],
    "explain-away-confounded-opponent-partner": [(0, 1), (3, 4)],
    "explain-away-diverse-confounded-partner": [(0, 1), (3, 4)],
    "round-robin-19": [(1, 2)], "round-robin-20": [(1, 2)],
}


def consistency(preds, scs, sids):
    out = {}
    for meth, d in preds.items():
        devs = []
        for s in sids:
            pat = scs[s].pattern
            if pat not in EXCHANGEABLE or s not in d:
                continue
            for v in d[s]:
                devs += [abs(v["mean"][a] - v["mean"][b]) for a, b in EXCHANGEABLE[pat]]
        if devs:
            out[meth] = float(np.mean(devs))
    return out


# ---------------------------------------------------------------------------- ROC
def roc_data(progs, ref, scs, tau=15.0):
    """Items = (scenario, query, single program k). Error: |m_k - ref| > tau.
    Score: disagreement (SD) among the other 9 programs on that query (leave-one-out),
    and the vignette-level mean of that SD across all 8 queries."""
    rows = []
    for sid, recs in progs.items():
        if len(recs) < 10 or sid not in ref:
            continue
        m, s, lz, lzc = program_arrays(recs, 10)
        rm = ref_arrays(ref, sid)[0]
        for k in range(10):
            others = np.delete(m, k, axis=0)
            sd_q = others.std(0)
            for q in range(8):
                rows.append(dict(sid=sid, cond=scs[sid].condition, q=q, k=k,
                                 err=float(abs(m[k, q] - rm[q])), sd_item=float(sd_q[q]),
                                 sd_vignette=float(sd_q.mean()),
                                 sd_all=float(m[:, q].std())))
    return rows


def auc_with_ci(y, x, groups, nboot=500):
    y, x, groups = map(np.asarray, (y, x, groups))
    auc = roc_auc_score(y, x)
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    boots = []
    for _ in range(nboot):
        gs = RNG.choice(ug, len(ug))
        ii = np.concatenate([idx_by[g] for g in gs])
        if len(np.unique(y[ii])) == 2:
            boots.append(roc_auc_score(y[ii], x[ii]))
    return float(auc), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# ============================================================================ main
def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scs, ref, progs, base = load()
    complete = {sid for sid, r in progs.items() if len(r) >= 10}
    print("vignettes with 10 valid programs:", len(complete), "/", len(scs))
    preds = method_predictions(scs, ref, progs, base)
    summary = {"n_complete": len(complete), "conditions": {}}

    # validity / sampling stats
    stats = {}
    for cond in CONDS:
        att = val = 0
        for sid in scs:
            if scs[sid].condition != cond:
                continue
            fs = sorted((ROOT / "data/programs" / sid).glob("attempt*.json"))
            recs = [json.loads(f.read_text()) for f in fs]
            # attempts needed to reach the 10th valid program
            nv = 0
            for r in recs:
                att += 1
                nv += bool(r.get("valid"))
                if nv >= 10:
                    break
            val += min(nv, 10)
        stats[cond] = dict(attempts=att, valid=val, validity_rate=val / max(att, 1))
    summary["program_validity"] = stats

    for cond in CONDS:
        sids = sorted(s for s in complete if scs[s].condition == cond)
        if not sids:
            continue
        # also require reference + baseline coverage
        agr = agreement(preds, ref, sids)
        gsa = general_sign_agreement(preds, ref, sids)
        con = consistency(preds, scs, sids) if cond != "novel" else {}
        # disagreement & weight concentration
        sds, ess, maxw = [], [], []
        for s in sids:
            m, _, lz, lzc = program_arrays(progs[s], 10)
            sds.append(m.std(0).mean())
            w = weights("bma_cond", lz, lzc)
            ess.append(1 / np.sum(w ** 2))
            maxw.append(w.max())
        summary["conditions"][cond] = dict(
            n=len(sids), agreement=agr, sign_agreement=gsa, consistency=con,
            program_disagreement_sd=float(np.mean(sds)),
            bma_effective_num_models=float(np.mean(ess)), bma_max_weight=float(np.mean(maxw)))

    sig, sig_detail = signature_scores({k: {s: v for s, v in d.items() if s in complete or k == "Reference model"}
                                        for k, d in preds.items()}, ref, scs)
    summary["signatures"] = {m: {c: dict(acc=float(np.mean(v)), n=len(v)) for c, v in d.items()} for m, d in sig.items()}
    summary["signature_detail"] = {m: {f"{c} | {n}": float(np.mean(v)) for (c, n), v in d.items()}
                                   for m, d in sig_detail.items()}

    # ROC
    rows = roc_data({s: progs[s] for s in complete}, ref, scs)
    roc = {}
    for tau in [10.0, 15.0, 20.0]:
        for cond in CONDS + ["all"]:
            rr = [r for r in rows if cond == "all" or r["cond"] == cond]
            if not rr:
                continue
            y = [abs(r["err"]) > tau for r in rr]
            if len(set(y)) < 2:
                continue
            g = [r["sid"] for r in rr]
            for score in ["sd_item", "sd_vignette"]:
                roc[f"tau={tau:.0f}|{cond}|{score}"] = dict(
                    zip(["auc", "lo", "hi"], auc_with_ci(y, [r[score] for r in rr], g)),
                    base_rate=float(np.mean(y)), n=len(y))
    summary["roc"] = roc
    json.dump(rows, open(RES / "roc_rows.json", "w"))
    json.dump(summary, open(RES / "summary.json", "w"), indent=1, default=float)

    # ------------------------------------------------------------------ figures
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    C = {"Equal-weight": "#4C78A8", "BMA (outcome evidence)": "#E45756", "BMA": "#F58518"}
    conds = [c for c in CONDS if c in summary["conditions"]]
    fig, axes = plt.subplots(1, len(conds), figsize=(4.2 * len(conds), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, cond in zip(axes, conds):
        a = summary["conditions"][cond]["agreement"]
        single = a["MSA single (any draw)"]["MAE"]
        for name, col in C.items():
            if cond != "novel" and name == "BMA":
                continue  # identical to outcome-evidence BMA without considerations
            ys = [single] + [a[f"{name} K={K}"]["MAE"] for K in KS[1:]]
            lo = [a["MSA single (any draw)"]["MAE_lo"]] + [a[f"{name} K={K}"]["MAE_lo"] for K in KS[1:]]
            hi = [a["MSA single (any draw)"]["MAE_hi"]] + [a[f"{name} K={K}"]["MAE_hi"] for K in KS[1:]]
            ax.plot(KS, ys, "o-", color=col, label=name if name != "BMA (outcome evidence)" or cond != "novel" else "BMA (outcome evidence)")
            ax.fill_between(KS, lo, hi, color=col, alpha=0.12)
        for lab, ls in [("LLM direct", ":"), ("LLM CoT", "--")]:
            if lab in a:
                ax.axhline(a[lab]["MAE"], color="gray", ls=ls, label=lab)
        ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels(KS)
        ax.set_title(COND_LABEL[cond]); ax.set_xlabel("K programs")
    axes[0].set_ylabel("MAE vs. reference model (0-100 scale)")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig1_mae_vs_K.png", dpi=180); plt.close(fig)

    # signatures
    meths = ["LLM direct", "LLM CoT", "MSA single (any draw)", "Equal-weight K=10", "BMA (outcome evidence) K=10", "BMA K=10", "Reference model"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    wdt = 0.8 / len(meths)
    for i, mth in enumerate(meths):
        if mth not in summary["signatures"]:
            continue
        ys = [summary["signatures"][mth].get(c, {}).get("acc", np.nan) for c in conds]
        ax.bar(np.arange(len(conds)) + i * wdt, ys, wdt, label=mth)
    ax.set_xticks(np.arange(len(conds)) + 0.4 - wdt / 2); ax.set_xticklabels([COND_LABEL[c] for c in conds])
    ax.set_ylabel("Human signatures reproduced"); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG / "fig2_signatures.png", dpi=180); plt.close(fig)

    # ROC curves
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for ax, score in zip(axes, ["sd_item", "sd_vignette"]):
        for cond in conds + ["all"]:
            rr = [r for r in rows if cond == "all" or r["cond"] == cond]
            y = [r["err"] > 15 for r in rr]
            if len(set(y)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y, [r[score] for r in rr])
            auc = roc.get(f"tau=15|{cond}|{score}", {}).get("auc", np.nan)
            ax.plot(fpr, tpr, label=f"{COND_LABEL.get(cond, 'All')} (AUC={auc:.2f})",
                    lw=2.2 if cond == "all" else 1.2, color="k" if cond == "all" else None)
        ax.plot([0, 1], [0, 1], color="lightgray", ls="--")
        ax.set_xlabel("False alarm rate"); ax.set_ylabel("Hit rate")
        ax.set_title("Item-level disagreement" if score == "sd_item" else "Vignette-level disagreement")
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "fig3_roc.png", dpi=180); plt.close(fig)

    # disagreement by condition
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    for i, cond in enumerate(conds):
        vals = [program_arrays(progs[s], 10)[0].std(0).mean() for s in complete if scs[s].condition == cond]
        ax.boxplot(vals, positions=[i], widths=0.5)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([COND_LABEL[c] for c in conds], fontsize=8)
    ax.set_ylabel("SD of program answers (mean over queries)")
    fig.tight_layout(); fig.savefig(FIG / "fig4_disagreement.png", dpi=180); plt.close(fig)

    print_report(summary)
    return summary


def print_report(S):
    print(json.dumps(S["program_validity"], indent=1))
    for cond, d in S["conditions"].items():
        print(f"\n=== {cond} (n={d['n']}) disagreementSD={d['program_disagreement_sd']:.2f} "
              f"ESS={d['bma_effective_num_models']:.2f} maxw={d['bma_max_weight']:.2f}")
        for m, a in sorted(d["agreement"].items(), key=lambda x: x[1]["MAE"]):
            print(f"  {m:32s} MAE={a['MAE']:5.2f} [{a['MAE_lo']:.2f},{a['MAE_hi']:.2f}] r={a['r']:.3f} WD={a['WD']:.2f} "
                  f"sign={d['sign_agreement'].get(m, float('nan')):.3f} cons={d['consistency'].get(m, float('nan')):.2f}")
    print("\nSignatures:")
    for m, d in S["signatures"].items():
        print(f"  {m:32s}", {c: round(v['acc'], 3) for c, v in d.items()})
    print("\nROC:")
    for k, v in S["roc"].items():
        print(f"  {k:40s} AUC={v['auc']:.3f} [{v['lo']:.3f},{v['hi']:.3f}] base={v['base_rate']:.2f} n={v['n']}")


if __name__ == "__main__":
    main()
