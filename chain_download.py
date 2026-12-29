"""Resume pinned downloads across serial debug allocations; never convert or train."""

import fcntl
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

from download_data import verify_snapshot
from prepare_data import HOME, REPO, REVISION

ROOT = HOME / "experiments/prolong128k"


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def progress(source):
    return sum(p.stat().st_size for p in source.rglob("*")
               if p.is_file() and (p.suffix == ".mds" or p.suffix == ".incomplete"))


def completed(source):
    receipt = source / "SOURCE.json"
    if not receipt.is_file():
        return False
    data = json.loads(receipt.read_text())
    return (data.get("repo") == REPO and data.get("revision") == REVISION
            and data.get("metadata_only") is False)


def main():
    data = ROOT / "data"
    job = os.environ["PBS_JOBID"]
    source = data / "source"
    successor = None
    with (data / "preparation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if completed(source):
                counts = verify_snapshot(source)
                save(data / "DOWNLOAD_DONE.json", {
                    "job": job, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                    **counts, "conversion_started": False, "training_submitted": False,
                })
                print("[DONE] Full pinned download verified; no conversion/training.", flush=True)
                return 0
            state_path = data / "DOWNLOAD_CHAIN.json"
            previous = json.loads(state_path.read_text()) if state_path.exists() else {}
            before = progress(source)
            stalled = previous.get("stalled", 0) + 1 if previous.get("bytes") == before else 0
            if stalled >= 3:
                raise RuntimeError("Three allocations without download growth; stopping.")
            if (data / "DOWNLOAD_HALT").exists():
                raise RuntimeError("DOWNLOAD_HALT exists; inspect before restarting.")
            # Reserve before downloading so PBS walltime termination cannot lose the chain.
            result = subprocess.run(
                ["qsub", "-q", "debug", "-l", "select=1", "-l", "walltime=01:00:00",
                 "-W", f"depend=afterany:{job}", "-j", "oe",
                 "-o", str(ROOT / "logs" / f"download_after_{job}.log"),
                 str(HOME / "job_download_data.sh")],
                check=True, capture_output=True, text=True, timeout=45,
            )
            successor = result.stdout.strip()
            if not successor.split(".")[0].isdigit():
                raise RuntimeError(f"Unexpected qsub response: {successor!r}")
            save(state_path, {"job": job, "successor": successor,
                              "bytes": before, "stalled": stalled})
            print(f"[CHAIN] Reserved {successor} after {job}; existing bytes={before}", flush=True)
            process = subprocess.Popen([sys.executable, "-u", str(HOME / "download_data.py")])
            try:
                try:
                    rc = process.wait(timeout=3000)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    print("[CONTINUE] Download time slice ended; successor resumes cached files.",
                          flush=True)
                    return 0
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=30)
            if rc != 0:
                raise RuntimeError(f"Downloader failed rc={rc}; stopping automatic retries.")
            if not completed(source):
                raise RuntimeError("Downloader returned success without full pinned receipt.")
            counts = verify_snapshot(source)
            subprocess.run(["qdel", successor], check=True, capture_output=True,
                           text=True, timeout=25)
            successor = None
            save(data / "DOWNLOAD_DONE.json", {
                "job": job, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                **counts, "conversion_started": False, "training_submitted": False,
            })
            print("[DONE] Full pinned download verified; continuation cancelled.", flush=True)
            return 0
        except Exception as error:
            (data / "DOWNLOAD_HALT").write_text(f"{type(error).__name__}: {error}\n")
            if successor:
                subprocess.run(["qdel", successor], check=True, timeout=25)
            raise


if __name__ == "__main__":
    sys.exit(main())
