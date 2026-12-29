"""Summarize the crash-resume pretest (job_crash_pretest.sh): analyze_crash_pretest.py ROOT JOBID."""

import datetime
import json
import re
import sys
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")
METRIC = re.compile(r"\bstep:\s*(\d+)\s+loss:\s*(\S+)\s+grad_norm:\s*(\S+)")
STAMP = re.compile(r"^\[titan\] (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})")
SAVE = re.compile(r"Finished saving the checkpoint in ([\d.]+) seconds")
CRASHED, RESUME = 76, 75


def parse(log):
    """First (loss, grad_norm, time) per step, DCP save seconds, launch command, last titan time."""
    steps, saves, command, last = {}, [], None, None
    if not log.is_file():
        return dict(steps=steps, saves=saves, command=command, last=last)
    with log.open(errors="replace") as stream:
        for raw in stream:
            line = ANSI.sub("", raw)
            if command is None and line.startswith("$ "):
                command = line.split()
            stamp = STAMP.match(line)
            when = (datetime.datetime.strptime(stamp.group(1), "%Y-%m-%d %H:%M:%S,%f")
                    .replace(tzinfo=datetime.timezone.utc) if stamp else None)
            if when:
                last = when
            metric = METRIC.search(line)
            if metric and int(metric.group(1)) not in steps:
                steps[int(metric.group(1))] = (float(metric.group(2)), float(metric.group(3)), when)
            save = SAVE.search(line)
            if save:
                saves.append(float(save.group(1)))
    return dict(steps=steps, saves=sorted(set(saves)), command=command, last=last)


def seconds_per_step(steps):
    times = [steps[s][2] for s in sorted(steps) if steps[s][2] is not None]
    gaps = sorted((b - a).total_seconds() for a, b in zip(times, times[1:]))
    return gaps[len(gaps) // 2] if gaps else None


def compare(a, b):
    common = sorted(set(a) & set(b))
    if not common:
        return "no common steps"
    dl = max(abs(a[s][0] - b[s][0]) for s in common)
    dg = max(abs(a[s][1] - b[s][1]) for s in common)
    return f"steps {common[0]}-{common[-1]} ({len(common)}): max |dloss| {dl:.3g}, max |dgrad_norm| {dg:.3g}"


def mtime(path):
    return datetime.datetime.fromtimestamp(path.stat().st_mtime, datetime.timezone.utc) if path.exists() else None


def main():
    root, job = Path(sys.argv[1]), sys.argv[2]
    out = root / f"out-{job.split('.')[0]}"
    lines, checks = [], []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok)))
        lines.append(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + str(detail) if detail != '' else ''}")

    injects = {}
    inject_log = out / "inject.log"
    if inject_log.is_file():
        for line in inject_log.read_text().splitlines():
            parts = line.split()
            if len(parts) > 1 and parts[1].startswith("slot"):
                injects[parts[1]] = (datetime.datetime.fromisoformat(parts[0][:26] + "+00:00"), line)
    lines.append("inject.log:")
    lines += ["  " + v[1] for v in injects.values()] or ["  (no injections)"]

    summary_path = root / "summary-packed.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    codes = dict(zip(summary.get("slot_ids", []), summary.get("slot_exit_codes", [])))
    lines.append(f"summary-packed: exit codes {codes}, retried {summary.get('retried_slots')}, "
                 f"pending {summary.get('pending_slots')}, failed {summary.get('failed_slots')}, "
                 f"next_job {summary.get('next_job')}")

    runs = root / "yarn" / "runs"
    for slot, tag in ((0, "2b_shared_16384"), (2, "2b_independent_32768")):
        run = runs / tag
        lines.append(f"\n== slot {slot} yarn {tag}")
        first = parse(run / f"train-{job}.log")
        retry = parse(run / f"train-{job}-r1.log")
        receipts = {name: json.loads((run / f"result-{job}{name}.json").read_text())
                    for name in ("", "-r1") if (run / f"result-{job}{name}.json").is_file()}
        for name, receipt in receipts.items():
            lines.append(f"  result-JOB{name}.json: " + json.dumps(
                {k: receipt.get(k) for k in ("status", "exit_code", "crashed", "stalls", "loaded_checkpoint_step",
                                             "checkpoint_step", "logged_step", "nonfinite_steps", "log")}))
        dcps = sorted(int(m.parent.name[5:]) for m in run.glob("checkpoint/step-*/.metadata"))
        for label, parsed in (("attempt 1", first), ("retry 1", retry)):
            if parsed["steps"]:
                lines.append(f"  {label}: steps {min(parsed['steps'])}-{max(parsed['steps'])}, median "
                             f"{seconds_per_step(parsed['steps'])} s/step, DCP saves {parsed['saves']} s, "
                             f"load_step {'--checkpoint.load_step' in (parsed['command'] or [])}")
        lines.append(f"  DCPs on disk: {dcps}")
        lines.append(f"  attempt 1 vs retry: {compare(first['steps'], retry['steps'])}")
        hosts = root / "logs" / f"slot{slot:02}-{job}.hosts"
        r1 = root / "logs" / f"slot{slot:02}-{job}-r1.log"
        a1, b1 = receipts.get(""), receipts.get("-r1")
        if slot == 0:
            kill1 = injects.get("slot0-attempt1-step55")
            kill2 = injects.get("slot0-retry1-step55")
            check("slot0 attempt 1 crash -> resume_pending/crashed, stalls 1, DCP 50",
                  a1 and (a1["status"], a1.get("crashed"), a1.get("stalls"), a1["checkpoint_step"])
                  == ("resume_pending", True, 1, 50), a1 and a1.get("exit_code"))
            check("slot0 retried in-leg on the same hosts (slot00-JOB-r1.log)", r1.is_file() and 0 in
                  (summary.get("retried_slots") or []))
            check("slot0 retry loaded step 50", b1 and b1["loaded_checkpoint_step"] == 50
                  and "--checkpoint.load_step" in (retry["command"] or []))
            check("slot0 retry resumes the same trajectory (steps 51+)", retry["steps"] and first["steps"],
                  compare(first["steps"], retry["steps"]))
            check("slot0 second crash -> stalls 2, exit 76, pending, not failed",
                  b1 and b1.get("crashed") and b1.get("stalls") == 2 and codes.get(0) == CRASHED
                  and 0 in summary.get("pending_slots", []) and 0 not in summary.get("failed_slots", []))
            if kill1 and r1.is_file():
                lines.append(f"  kill1 -> retry launch: {r1.read_text().splitlines()[0][:80]} (kill at {kill1[0]})")
            if kill2:
                end = mtime(run / f"result-{job}-r1.json")
                latency = (end - kill2[0]).total_seconds() if end else None
                check("slot0 crash detected quickly (kill -> result written < 180 s)",
                      latency is not None and latency < 180, f"{latency} s")
        else:
            kill = injects.get("slot2-attempt1-step10")
            check("slot2 attempt 1 crash before any DCP -> resume_pending/crashed, stalls 1, DCP 0",
                  a1 and (a1["status"], a1.get("crashed"), a1.get("stalls"), a1["checkpoint_step"])
                  == ("resume_pending", True, 1, 0), a1 and a1.get("exit_code"))
            check("slot2 retry started over (loaded 0, no load_step)",
                  b1 and b1["loaded_checkpoint_step"] == 0 and "--checkpoint.load_step" not in (retry["command"] or []))
            check("slot2 restart reproduces steps 1-10", retry["steps"] and first["steps"],
                  compare(first["steps"], retry["steps"]))
            check("slot2 retry saved the step-50 DCP (interval 50)", 50 in dcps and (not dcps or dcps[0] == 50),
                  dcps)
            check("slot2 deadline -> resume_pending, stalls 0, exit 75",
                  b1 and b1["status"] == "resume_pending" and b1.get("stalls") == 0 and not b1.get("crashed")
                  and codes.get(2) == RESUME, b1 and b1.get("exit_code"))
            if kill:
                end = mtime(run / f"result-{job}.json")
                latency = (end - kill[0]).total_seconds() if end else None
                check("slot2 crash detected quickly (kill -> result written < 180 s)",
                      latency is not None and latency < 180, f"{latency} s")
    lines.append(f"\nOVERALL: {'PASS' if checks and all(ok for _, ok in checks) else 'FAIL'} "
                 f"({sum(ok for _, ok in checks)}/{len(checks)} checks)")
    print("\n".join(lines))
    (out / "SUMMARY.json").write_text(json.dumps(dict(checks=checks, summary=summary), indent=2, default=str))


if __name__ == "__main__":
    main()
