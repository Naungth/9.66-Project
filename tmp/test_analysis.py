"""Smoke test for analysis.py using SIMULATED programs (reference + noise). Test only."""
import sys, json, numpy as np
sys.path.insert(0, 'src'); import analysis as A
A.RES_SAVE = False
scs, ref, _, base = A.load()
rng = np.random.default_rng(1)
fake = {}
noise = {'explicit': 4, 'implicit': 9, 'novel': 14}
for sid, sc in scs.items():
    recs = []
    for k in range(10):
        bias = rng.normal(0, noise[sc.condition], 8)
        ans = {}
        for q in A.QKEYS:
            s = np.clip(np.array(ref[sid][q]['samples']) + bias[int(q[-1]) - 1], 0, 100)
            ans[q] = dict(mean=float(s.mean()), samples=s.tolist())
        recs.append(dict(valid=True, result=dict(logZ=float(-3 - np.abs(bias).mean() / 5), logZcons=0.0, answers=ans)))
    fake[sid] = recs
A.load = lambda: (scs, ref, fake, base)
A.RES = A.ROOT / 'tmp' / 'test_results'; A.RES.mkdir(exist_ok=True)
A.FIG = A.RES / 'figures'; A.FIG.mkdir(exist_ok=True)
A.main()
