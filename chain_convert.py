"""Resumable debug/parallel capacity conversion with verified completion; never train."""

import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

from prepare_data import HOME, atomic_json

ROOT = HOME / "experiments/prolong128k"


def execution():
    queue = os.environ.get("PROLONG_CONVERT_QUEUE", "debug")
    if queue == "debug":
        return queue, 1, "01:00:00", 2400, 3000
    if queue == "capacity":
        return queue, 6, "06:00:00", 6 * 3600 - 1200, 6 * 3600 - 600
    raise ValueError(f"Unsupported conversion queue: {queue}")


def progress(data):
    path = data / "prolong.pending/CONVERSION_STATE.json"
    if not path.exists():
        return 0
    state = json.loads(path.read_text())
    return sum(s["records"] for s in state["manifest"]["subsets"].values())


def acquire_lock(lock, timeout=300):
    deadline = time.monotonic() + timeout
    waiting = False
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError("Conversion lock still busy after bounded handover wait.")
            if not waiting:
                print("[WAIT] Previous allocation lock still held; waiting up to 300s.", flush=True)
                waiting = True
            time.sleep(min(5, max(0, deadline - time.monotonic())))


def main():
    data = ROOT / "data"
    job = os.environ["PBS_JOBID"]
    successor = None
    queue, nodes, walltime, budget, timeout = execution()
    with (data / "preparation.lock").open("a") as lock:
        acquired = False
        try:
            acquire_lock(lock)
            acquired = True
            if (data / "CONVERSION_HALT").exists():
                raise RuntimeError("CONVERSION_HALT exists; inspect before retrying.")
            state_path = data / "CONVERSION_CHAIN.json"
            previous = json.loads(state_path.read_text()) if state_path.exists() else {}
            before = progress(data)
            stalled = previous.get("stalled", 0) + 1 if previous.get("records") == before else 0
            if stalled >= 3 and not (data / "prolong/manifest.json").exists():
                raise RuntimeError("Three allocations without committed record growth.")
            result = subprocess.run(
                ["qsub", "-q", queue, "-l", f"select={nodes}", "-l", f"walltime={walltime}",
                 "-W", f"depend=afterany:{job}", "-j", "oe",
                 "-v", f"PROLONG_CONVERT_QUEUE={queue}",
                 "-o", str(ROOT / "logs" / f"convert_after_{job}.log"),
                 str(HOME / "job_convert_data.sh")],
                check=True, capture_output=True, text=True, timeout=45,
            )
            successor = result.stdout.strip()
            if not successor.split(".")[0].isdigit():
                raise RuntimeError(f"Unexpected qsub response: {successor!r}")
            atomic_json(state_path, {"job": job, "successor": successor,
                                     "records": before, "stalled": stalled})
            print(f"[CHAIN] Reserved {successor}; committed records={before}", flush=True)
            command = [sys.executable, "-u", str(HOME / "prepare_data.py"),
                "--source", str(data / "source"),
                "--source-tokenizer", str(HOME / "validation/mds_sample/tokenizer"),
                "--output", str(data / "prolong"), "--resume", "--budget-seconds", str(budget)]
            if nodes > 1:
                command = ["mpiexec", "-n", str(nodes), "-ppn", "1",
                           sys.executable, "-u", "-m", "mpi4py.futures",
                           *command[2:], "--mpi-workers", str(nodes - 1)]
            print(f"[EXECUTION] queue={queue} nodes={nodes} walltime={walltime} "
                  f"budget={budget}; command={command}", flush=True)
            process = subprocess.Popen(command)
            try:
                try:
                    rc = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    print("[CONTINUE] Time slice ended; replay from atomic checkpoint.", flush=True)
                    return 0
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
            if rc == 124:
                print("[CONTINUE] Checkpoint saved; next allocation resumes.", flush=True)
                return 0
            if rc != 0:
                raise RuntimeError(f"Conversion/verification failed rc={rc}")
            manifest = json.loads((data / "prolong/manifest.json").read_text())
            if not manifest["complete"]:
                raise RuntimeError("Full conversion required; smoke output refused")
            counts = {
                size: {
                    "training_tokens": sum(s["tokens"][size]
                                          for s in manifest["subsets"].values()),
                    "training_documents": sum(s["documents"]
                                             for s in manifest["subsets"].values()),
                    "heldout_tokens": manifest["heldout"]["tokens"][size],
                    "heldout_documents": manifest["heldout"]["documents"],
                } for size in ("2b", "20b")
            }
            subprocess.run(["qdel", successor], check=True, capture_output=True,
                           text=True, timeout=25)
            successor = None
            atomic_json(data / "PREPARED.json", {
                "job": job, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "counts": counts, "gpu_training_submitted": False,
            })
            print("[DONE] Full conversion and checksums verified; successor cancelled.", flush=True)
            return 0
        except Exception as error:
            (data / "CONVERSION_HALT").write_text(f"{type(error).__name__}: {error}\n")
            if successor:
                subprocess.run(["qdel", successor], check=True, timeout=25)
            raise
        finally:
            if acquired:
                fcntl.flock(lock, fcntl.LOCK_UN)


if __name__ == "__main__":
    sys.exit(main())
