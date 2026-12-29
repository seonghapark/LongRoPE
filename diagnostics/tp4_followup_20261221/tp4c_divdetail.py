import glob, importlib.util, os, sys
from multiprocessing import Pool
D = "/lus/flare/projects/datascience/seonghapark/LongRoPE/diagnostics"
spec = importlib.util.spec_from_file_location("t4", f"{D}/tp4_gradnorm_20261221/tp4_summary.py")
t4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t4)
def one(run):
    ranks = t4.load_probe(os.path.join(run, "probe"))
    res = []
    for s in (1, 2):
        dv, ng, worst = t4.tp_divergence(ranks, s)
        if dv:
            top = sorted(worst.items(), key=lambda kv: -kv[1])[:4]
            res.append((s, dv, ng, top))
    return os.path.relpath(run, D), res
if __name__ == "__main__":
    runs = []
    for pat in sys.argv[1:]:
        runs += sorted(glob.glob(pat))
    with Pool(12) as p:
        for name, res in p.imap(one, runs):
            for s, dv, ng, top in res:
                print(f"{name} step{s} diverged {dv}/{ng} groups: " + ", ".join(f"{k}={v:.1e}" for k, v in top))
    print(f"scanned {len(runs)} runs")
