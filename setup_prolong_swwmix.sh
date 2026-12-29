#!/bin/bash
# After the sww 64K+512K mix conversion passes (manifest.json written by
# prepare_sww_mix.py finalize): create the ProLong sww-mix experiment root once,
# with the same schedule as prolong_capacity_4x16_20261125 (400 steps x 4,194,304
# tokens, 8x2 groups, milestone_count 8) plus a packed prod plan, and submit its
# 1-node HF cache job once. Safe to call repeatedly and from a login or compute node.
# Training itself is submitted separately: run --packed (job_prolong_wave.sh with
# PROLONG_WAVE_PACKED=1, -q prod -l select=288 -l walltime=12:00:00); it refuses to
# start until CACHE_READY.json from the cache job matches the plan's data_path.
set -eo pipefail
if ! type module >/dev/null 2>&1; then source /etc/profile >/dev/null 2>&1 || true; fi
module load frameworks/2026.1.0 >/dev/null 2>&1
base=/lus/flare/projects/datascience/seonghapark
home=$base/LongRoPE
py=$base/venv/bin/python
data=$home/experiments/data_prolong_swwmix_20261217
root=$home/experiments/prolong_swwmix_4x16_400_20261217
export PYTHONPATH=$home/runtime PYTHONWARNINGS=ignore
if [[ ! -f $data/manifest.json ]]; then
    echo "$(date -u +%FT%TZ) setup: no training manifest in $data; conversion not finished" >&2
    exit 1
fi
exec 9>>"$data/_work/setup.lock"
flock -n 9 || { echo "setup already running elsewhere"; exit 0; }
if [[ ! -d $root ]]; then
    "$py" "$home/prolong_wave.py" "$root" prepare --capacity --dataset prolong --data-path "$data"
    "$py" "$home/prolong_wave.py" "$root" configure-fixed
    "$py" - "$root" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
def save(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)
for method in ("yarn", "longrope"):
    path = root / method / "plan.json"
    plan = json.loads(path.read_text())
    plan["milestone_count"] = 8
    save(path, plan)
path = root / "plan.json"
plan = json.loads(path.read_text())
plan.update(groups=[[2 * g, 2 * g + 1] for g in range(8)], slot_nodes={"2b": 4, "20b": 8},
            walltime="11:00:00")
# User decision 2026-12-17: ProLong training (2B and 20B, YaRN and LongRoPE) runs in
# packed prod jobs, same 20B layout as the PG19 chain. All 16 slots fit at once:
# 2B 8 x 4 + 20B 2x64 + 2x32 + 2x16 + 2x16 = 288 nodes (prod -> queue small, 12 h).
plan["stage_nodes"] = {"20b_shared_16384": 16, "20b_independent_32768": 16,
                       "20b_independent_65536": 32, "20b_independent_131072": 64}
plan["packed"] = {"queue": "prod", "nodes": 288, "walltime": "12:00:00",
                  "slots": [0, 1, 2, 3, 4, 5, 6, 7, 14, 15, 12, 13, 10, 11, 8, 9]}
save(path, plan)
print(f"prepared {root}: data_path {plan['data_path']}")
EOF
fi
if [[ ! -s $root/cache-job ]]; then
    job=$(qsub -A AuroraGPT -q debug -l select=1 -l walltime=01:00:00 -l filesystems=home:flare \
        -N prolong_swwmix_cache -o "$root/logs/cache.pbs.log" \
        -v "PROLONG_WAVE_ROOT=$root,PROLONG_WAVE_ACTION=cache" "$home/job_prolong_wave.sh")
    echo "$job" > "$root/cache-job"
    printf 'cache\t%s\tdebug 1n 1h, HF Arrow cache of the sww mix\n' "$job" >> "$root/submissions.tsv"
    echo "$(date -u +%FT%TZ) setup: submitted cache job $job"
else
    echo "cache job already submitted: $(cat "$root/cache-job")"
fi
# User decision 2026-12-17: submit ProLong training (packed prod, 288 nodes, 12 h) so
# that it starts as soon as the cache job succeeds (afterok). If the cache job fails,
# PBS drops this job; run --packed also re-checks CACHE_READY.json against data_path.
if [[ ! -s $root/packed-job ]]; then
    cache=$(cat "$root/cache-job")
    job=$(qsub -A AuroraGPT -q prod -l select=288 -l walltime=12:00:00 -l filesystems=home:flare \
        -N prolong_packed -o "$root/logs" -W "depend=afterok:$cache" \
        -v "PROLONG_WAVE_ROOT=$root,PROLONG_WAVE_PACKED=1" "$home/job_prolong_wave.sh")
    echo "$job" > "$root/packed-job"
    printf 'packed-leg1\t%s\t288n prod 12h, afterok cache %s\n' "$job" "$cache" >> "$root/submissions-packed.tsv"
    echo "$(date -u +%FT%TZ) setup: submitted ProLong packed prod job $job (afterok $cache)"
else
    echo "ProLong packed job already submitted: $(cat "$root/packed-job")"
fi
