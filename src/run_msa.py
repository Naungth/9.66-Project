"""Run K-program MSA synthesis + SMC inference over all vignettes (resumable).

Usage: python src/run_msa.py K WORKERS [MAX_ATTEMPTS=20]. Re-running with a larger
MAX_ATTEMPTS tops up vignettes that hit the cap with fewer than K valid programs."""
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import msa
import stimuli

K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 12
MAX_ATTEMPTS = int(sys.argv[3]) if len(sys.argv) > 3 else 20
lock = threading.Lock()


def log(msg):
    with lock:
        print(msg, flush=True)


def job(sc):
    for _ in range(3):
        try:
            v = msa.synthesize(sc, K=K, max_attempts=MAX_ATTEMPTS, log=log)
            log(f"DONE {sc.id} valid={len(v)}")
            return
        except Exception:  # transport failure: retry the scenario (resumes from cache)
            log(f"ERROR {sc.id}\n{traceback.format_exc()[-800:]}")


if __name__ == "__main__":
    scs = stimuli.load_all()
    # interleave conditions so partial results stay balanced
    order = sorted(scs, key=lambda s: (s.pattern, s.sport, s.condition))
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(job, order))
    log("ALL DONE")
