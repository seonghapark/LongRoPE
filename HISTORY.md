# Training history and investigations

The detailed log behind [README.md](README.md): what happened, the evidence, and the
backups. The README holds the current setup and how things work; this file keeps every
job id, measurement and decision. Times are UTC; "user" marks a decision by the user.

## Contents

- [Since 2026-12-23](#since-2026-12-23): [queue and legs](#queue-and-legs),
  [initialization and saves](#initialization-and-saves),
  [20B CP2 SIGSEGV and `pre_stream`](#20b-32k-cp2-sigsegv-and-pre_stream),
  [NaN steps](#nan-steps), [ProLong load and data-fetch speed](#prolong-load-and-data-fetch-speed)
- [Before 2026-12-23 (state on 2026-12-17)](#before-2026-12-23-state-on-2026-12-17)
- [Controller validation (pre-tests and checks)](#controller-validation-pre-tests-and-checks)
- [TP4 run-to-run differences](#tp4-run-to-run-differences-2026-12-2122-closed-without-a-fix)

## Since 2026-12-23

### Queue and legs

- **12-23 15:54Z, user: prod legs replaced by 1 h `debug-scaling` legs.** The prod
  legs had waited ~144 h in `small`; 9222847/9223158 (12 h) and 9249460/9249461 (6 h)
  were deleted and their queue age is lost. PG19 became a chain of 256-node 1 h legs
  (leg 1 **9253619**), each submitting its successor with `afterok`. `packed` is
  `debug-scaling`, 256 nodes, `01:00:00` in both roots and in the combined coordinator
  (backups `*.bak_20261223_dbg1h`). `packed.slots` was reordered so the 20B 32K slots
  (10, 11) launch first: the tightest slot loses no time to the 30 s launch stagger.
  PG19 leg 1 ran 10-15 and 2B 0, 1, 4-7 on 248 nodes; 20B 16K (8, 9) and chains 16, 17
  were deferred. ProLong was to follow PG19 (plan switched, not submitted).
- **12-23 20:20Z, user: ProLong first.** PG19 leg 3 9254293 (236 nodes, queued since
  18:47Z) was deleted and ProLong leg 1 **9254638** (debug-scaling, 256 nodes, 1 h)
  submitted. Expected launch: 20B 32K/64K/128K (slots 10-15, 224 nodes) and all 2B base
  slots 0-7 (32 nodes); 20B 16K (8, 9) deferred; chains 16, 17 wait for their parents.
  Legs chain with `afterok`, so PG19 waits until ProLong has nothing pending.
- **12-23 ~21:30Z, user:** hold ProLong (leg 2 is `qhold`-ed when the leg submits it)
  and resume PG19. 20B 32K (slots 10, 11) leaves `packed.slots` of both roots until the
  SIGSEGV is fixed; its nodes go to 20B 16K (8, 9) (backups
  `plan.json.bak_20261223_no32k`). Out of `packed.slots`, 10/11 no longer count as
  pending, so a combined kickoff could start without them. PG19 restart (computed with
  `select_packed`): slots 13, 14, 15, 5, 6, 7, 8, 9 on 204 nodes; chains 16, 17 (64
  each) wait; 12 stays failed.
- **12-23 21:35-21:43Z:** the round-3 repro (9254794) was queued while ProLong leg 1
  ran, so ProLong's automatic successor qsub was refused at the leg end ("Maximum
  number of jobs", per-user Q limit, 8 retries). ProLong stopped with
  `submission_error` in its summary, all slots pending (no qdel needed: this is the
  "hold ProLong" decision). PG19 was queued behind the repro.
- **12-23 23:15:40Z:** PG19 restart leg 9254817 (204 nodes). At its end (12-24 00:11Z)
  the successor was refused as intended (round 4 queued). Saves: 20B 16K 15/15
  (YaRN/LongRoPE, first DCPs), LongRoPE 64K 45, YaRN 128K 50, 2B 128K 230/230;
  LongRoPE 2B 64K finished (all 2B except 128K clean). LongRoPE 20B 128K went NaN
  ([NaN steps](#nan-steps)). Pending slots 13, 14, 6, 7, 8, 9 (136 nodes); failed 12, 15.
- **12-24:** after the NaN recovery PG19 was resubmitted as **9255846** (232 nodes,
  slots 12, 13, 14, 15, 6, 7, 8, 9; chains 16, 17 wait for 20B 16K; `next_job` set
  before release). Legs 9255846 ... 9257049 (03:14-11:42Z, next 9257250) had no
  failures. Saved: YaRN 20B 64K 130, 128K 165, 16K 100; LongRoPE 20B 64K 165, 128K
  115, 16K 130; 2B 128K 350/350. After round 5, PG19 was resubmitted as 9258076
  (232 nodes, `next_job` set).
- **12-25 14:40Z, user: PG19 chain restart.** Leg 9261000 waited ~3 h, then PBS killed
  it at launch (14:02Z, Exit_status 265, "Not enough free nodes available and
  terminated"; no output, our script never ran), which stopped the chain. Resubmitted
  as 9261857 (held, `next_job` set, released; backup
  `summary-packed.json.bak_20261225_restart`): slots 12-15, 8-11 on 256 nodes; started
  15:21:44Z.
- **12-25 15:30Z, user: PG19 legs at 96 nodes; reverted 15:42Z (user).** `packed.nodes`
  256 -> 96 and `packed.slots` reordered to 10, 11 (20B 32K, the longest: ~22 legs
  left), 9, 12, 13, 8, 14, 15, then the done 2B slots and chains 16, 17 (backup
  `plan.json.bak_20261225_96n`). A greedy simulation on the last 7 legs' progress
  (~15 steps/leg, 32K ~13) gave ~27 legs at 96 nodes versus ~22 at 128-256 (32K-first
  order); the 2B chains (64 nodes each) are the tail. A run keeps its node count (the
  dataloader cannot reshard), so smaller leases only run fewer slots per leg; the first
  96-node leg would have run 10, 11, 9, 12, 8. Leg 9261857 had loaded the old plan, so
  its successor was submitted at 256; a login-node watcher
  (`logs/watch_qalter96-9261857.log`) was to run `qalter -A AuroraGPT -l select=96` on
  it while it waited on `afterok` (plain `qalter` fails in the `account_check` hook).
  Reason for the revert: 256-node legs had waited 3 min-2.3 h (one 3 h wait then a PBS
  kill), never days, and R9255937 (388 nodes, 12-28..1-11) is ~4% of the shared
  `lustre_scaling` pool. `plan.json` was restored from the backup (256 nodes, original
  order) and the watcher stopped before it acted.
- **12-26 16:39Z, user (options 1 and 3): checkpoint cleanup.** Deleted the
  non-milestone saves 365/380/395 of the four finished 20B runs (16K, 64K) and the two
  `poisoned/` NaN DCPs in this root (~3.4 TB), plus all 300 training-DCP `step-*`
  directories under `runs/` of `pg19_yarn_seeded`, `pg19_longrope_seeded` and
  `pg19_post50` (~25.7 TB; DCP files only, no symlinks into them). Kept: milestones
  50-350 and step 400 of every run (chain parents), the running 20B 32K runs, all
  ProLong saves, the old roots' exported `models/` (~6.7 TB) and all logs.
- **12-26 19:07Z: PG19 base sweep finished.** All 18 runs `clean` at step 400 (20B 32K
  YaRN/LongRoPE in leg 9267287). The packed chain ended without a successor; the
  combined chain job (slots 16-19 of both roots) waits for ProLong.
- **12-26 19:15Z, user: ProLong resumed** with leg 9267364 (256 nodes, held,
  `next_job` set, released; backup `summary-packed.json.bak_20261226_resume`), fast
  fetch and saves at 5 then every 10. Planned: 20B 64K/128K (12-15), all 2B (0-7),
  20B 32K (10, 11; HF init, `pre_stream`); 20B 16K (8, 9) and chains 16, 17 wait.
- **Restarting a stopped chain:** set `next_job` in the root's `summary-packed.json` to
  the new job id (a leg refuses any other id), then submit its `successor_command`
  without `-W depend` (or hold, qsub, set `next_job`, release).

### Initialization and saves

- **12-23, user: saves at 15, 30, 45, 50, 65, 80, 95, 100, ..., 395, 400.** The 15-step
  interval restarts at every 50-step milestone through a new trainer option,
  `--checkpoint.interval_from_milestone` (both `checkpoint.py` copies; the change only
  alters `_should_save` arithmetic), passed by `prolong_wave.train()`.
  `prolong_serial.CHECKPOINT_INTERVAL` became 15 and `FIRST_SAVE_STEP` (extra early
  save) 0. A leg has ~3,300 s; 15 steps of 20B 32K take ~2,655 s (177 s/step). A leg
  that ends between saves loses the steps since the last save.
- **12-23, user: base DCP instead of HF.** New base runs start from a model-only DCP of
  the HF base model instead of loading HF (six concurrent 20B HF loads would take
  ~1,000 s).
  - DCPs: `../agpt-20b-v2-512n-step-4000-dcp/step-0` (579 tensors, 83 GB, 16 files,
    stripe 8) and `../agpt-2b-v2-256n-step-92859-dcp/step-0` (111 tensors, 7.9 GB);
    `CONVERTED.json` records each.
  - Made by `convert_base_dcp.py`, which repeats `hf_load()` (the same
    `Llama3StateDictAdapter.from_hf`, then a cast to fp32), reloads the DCP and checks
    it bit for bit. Keys, shapes and dtypes match both trainers' models; the models
    have no persistent buffers.
  - `prolong_wave.slot()` seeds new base runs through `seed_initial_checkpoint()`
    (`step-0` symlinks), the path chain stages already use (9225546). Runs that had
    already started resume their own DCPs.
  - Tests: `test_prolong_wave` + `test_cumulative_chain`, 55 pass (2 new). Two older
    failures are unrelated: `test_conversion_resume` (no `streaming` module) and
    `xpu_launcher/test_post50` (its fake lacks `purge_before_milestone`).
  - PG19 leg 1 (9253619, 16:20-17:20Z): base-DCP loads took 129-195 s (a retry alone
    63-65 s) versus 787-946 s for HF in the pre-test. Step 1 matches the HF-init
    pre-test 9218468: 32K and 128K identical (2.93464/1.0695 and 3.47437/2.5771), 64K
    within 3e-5 (TP4 noise).
  - ProLong leg 1: new 2B independent runs (base DCP) start far above the PG19
    HF-init step-1 loss: 32K 4.57 vs 3.15, 64K 6.17 vs 3.87, 128K 9.16 vs 4.70 (grad
    norm 4167). Part is the data (2B 16K: 3.66 vs ~2.97), but the gap grows with
    length. To check: long-context RoPE scaling with base-DCP init for 2B (only the 20B
    DCP init was verified bit for bit).
- **12-23, user: 20B 32K back to HF.** `prolong_wave.HF_INIT_STAGES =
  {("20b", "independent", 32768)}`, so `base_checkpoint()` returns None and new runs of
  this stage load HF. For both existing 32K runs, `checkpoint/` (only step-0 symlinks)
  and `INIT_CHECKPOINT.json` moved to `removed_20261223_dcpinit/`, and `stalls` went
  from 2 to 0 (backup `result.json.bak_20261223_segv`). With no `checkpoint/` folder
  torchtitan loads HF; an empty folder would load nothing and train from random init,
  so the folder had to go. (DCP init was later ruled out as the SIGSEGV cause.)
- **12-24 ~18:20Z, user: `prolong_serial.FIRST_SAVE_STEP = 10`** (was 0; backup
  `prolong_serial.py.bak_20261224_firstsave`). 32K still starts from HF, and leg
  9253863 showed HF load 6.2 min, step 1 at 9.6 min, ~172 s/step: step 15 (~49.7 min
  after launch) misses the 50 min leg deadline, step 10 lands at ~38 min. Only runs
  that pass step 10 in an attempt save there.
- **12-25, user: per-root save schedule.** A root's `plan.json` may set
  `checkpoint_interval` and `first_save_step`; `prolong_wave.save_schedule()` falls
  back to `prolong_serial.CHECKPOINT_INTERVAL` (15) / `FIRST_SAVE_STEP` (10). ProLong
  sets 10 / 5 (saves 5, 10, 20, 30, 40, 50, 60, ...); PG19 has neither key and keeps
  15 / 10. Of the three load remedies ([ProLong speed](#prolong-load-and-data-fetch-speed))
  an early first save helps most: base DCPs are read once per run, and later resumes
  from the run's own sharded DCP took 62-117 s with eight 20B runs at once (PG19 leg
  9260816). The base DCP already spans 85 of 160 OSTs (not 8), so restriping gains at
  most ~2x. Backups `*.bak_20261225_saveplan`.

### 20B 32K (CP2) SIGSEGV and `pre_stream`

**Cause and fix.** `fsdp_tp_sync` "pre" calls the device-wide `torch.xpu.synchronize()`
(every queue on the device) before each TP-Partial norm-grad redistribute: 1032x per
step at GAS 8 (516 at 64K GAS 4, 129 at 128K GAS 1). Together with CP 2 this causes a
use-after-free of a Unified Runtime queue handle in SYCL `submit_barrier` on the FSDP
all-gather stream. `pre_stream` (current-stream sync) keeps the TP-race fix without the
crash and is in production since 12-24 ~18:20Z.

**Symptom (12-23).** 20B 32K (TP4, CP2) died 4/4 in PG19 leg 1 (9253619; YaRN and
LongRoPE, each with its in-leg retry; ranks 14, 117, 100, 70 on different nodes) while
64K/128K trained normally, and again from HF in leg 2 (9253863, 17:52-18:48Z, exit 0:
YaRN after step 3, `stalls` 1; LongRoPE at step 1 of its retry, `stalls` 2). Crash-log
review (20:25Z):
- All 7 crashes (4 DCP init + 3 HF init, so DCP init is ruled out) share one Python
  stack, FSDP2 `pre_backward -> wait_for_unshard -> _wait_all_gather_streams_on_event
  -> torch.xpu Stream.wait_event` (lines 494 or 496), in the first backward after a step
  boundary: step 2 (6 of 7) or step 4, never step 1. Leg-1 crashes came within ~30 s of
  the step-1 log (in-leg retry launched 16:27:58 / 16:28:38), i.e. in the first
  micro-batch backward of step 2, after step 1 had run 8 micro-batch backwards through
  the same path.
- Only CP 2 crashes: 32K (16 nodes, FSDP 16, GAS 8) and cum32K (combined pre-test
  9225184, 64 nodes, GAS 2, DCP init, step-6 backward, same stack; 9223681 at 19:07Z on
  12-17 crashed in a reduce-scatter). 64K/128K (CP 4) never crashed.
- Ruled out: the attention_norm TP all-reduce race (step-1 grads finite and equal to HF
  bit for bit; FSDP_TP_SYNC stats as in the pre-test, 1032 hooks per step); the 8-ppn
  barrier bug (loads completed, no device-guess warnings, `barrier(device_ids=...)`
  still at trainer.py:537 in both trainers); the CP rotation (20B already uses
  `alltoall`; the `allgather` retry for 20B 64K on 2026-11-16 crashed in FSDP
  reduce-scatter); `MPIR_CVAR_PROGRESS_TIMEOUT=1800` (added 12-17 21:06Z; 9223681
  crashed before it).
- Correction: pre-test 9218468 (12-17 00:11Z) ran HF-init YaRN 32K for only **11
  steps** (10 step boundaries, ended at the deadline, DCPs 5 and 10), not 225 ("225
  (32K)" in [Before 2026-12-23](#before-2026-12-23-state-on-2026-12-17) is a 12 h
  projection; the `HF_INIT_STAGES` comment in prolong_wave.py repeats the error). It did
  not crash, with the same command (only `--checkpoint.interval` 5 vs 15 and
  `interval_from_milestone` differ, both irrelevant before the first save), torch
  (frameworks/2026.1.0, unchanged since 09-24), trainer code and job environment except
  the MPI timeout. Step-1 loss, grad norm and memory match the legs; the 100 s
  `train_timeout_seconds` set after step 1 is the same; no watchdog/timeout/abort
  message precedes any crash.
- Crash site (torch 2.13 `_fsdp_param_group.py:487`): in backward, `wait_for_unshard`
  records a fresh `all_gather_copy_out_event` on the compute stream and makes the FSDP
  all-gather (copy-in) streams wait on it, i.e. a SYCL `ext_oneapi_submit_barrier` on
  those queues. A fresh event cannot be stale, so the fault is in the SYCL/Level Zero
  queue state (e.g. concurrent use from another thread), not in event lifetime.

**Repro rounds** (scripts in `diagnostics/segv_cp2_20261223/`; each runs the leg-1 32K
production command with `--checkpoint.load_only`):
- **Round 1 (user: debug queue), 9253847, 17:14-17:52Z:** `job_segv.sh`, 2 nodes 59
  min, 16 ranks (TP4, CP2, FSDP 2), GBS 16 (GAS 8, as in production), 3 steps. Arms A
  DCP init, B HF init, C DCP init + `xpu.synchronize`/`empty_cache`/device barrier after
  the load (`titan_train_postload.py`); output `run-<job>/SUMMARY.txt`. No repro: all
  three finished with matching losses (step 1 3.0392). Each arm had one rank die from
  signal 11 at process exit, after "Training completed" / "Process group destroyed" (a
  separate teardown crash).
- **Round 2, 9254669, 20:34-21:32Z:** `job_segv2.sh`, same 16 ranks with `segv_bt.so`
  preloaded (an LD_PRELOAD SIGSEGV handler that runs after Python's faulthandler and
  prints native frames as lib+offset, for addr2line, to `train.log` and
  `run-<job>/<arm>/segv-<host>-<pid>.txt`). Arms G8 (GAS 8, 25 min, ~8 step boundaries)
  and G1 (GAS 1, the rest, ~50). No crash: G8 reached step 8, G1 step 88, 94 boundaries x
  16 ranks, while production crashed 9/9 within 1-3 boundaries on 16 nodes. The fault
  needs production scale (FSDP 16 / 16+ nodes), beyond the 2-node debug queue. Options
  then: a 16-node debug-scaling repro (chosen) or `segv_bt.so` in production 32K runs
  (32K was excluded at the time).
- **Round 3 (user 21:35Z), 9254794, ended 22:36Z:** `job_segv16.sh`, the command
  unchanged on its own 16 nodes in debug-scaling (128 ranks, FSDP 16, GAS 8), base-DCP
  init, `segv_bt.so`, 12 steps. Arms P1, P2 production; T0 with `AGPT_FSDP_TP_SYNC`
  unset.
  - P1 reproduced it (21:54Z): rank 52 after step 1 (load 188 s, step-1 loss 2.93464),
    same stack (line 496).
  - P2 (pre again) never finished the DCP load in its 20 min (started 20 s after P1's
    crash; cause unknown, possibly a node left in a bad state).
  - **T0: load 110 s, 6 steps, no crash** (step-1 grad norm 1.0695, losses identical to
    production). Production crashed at the first boundary in 8/9 attempts, so 5 clean
    boundaries point at the hook (only 32K crashes; cum32K, GAS 2, crashed late, at step
    6). Likely mechanism: the device-wide wait races with oneCCL's use of the
    FSDP/collective queues and frees a runtime object still in use. The hook cannot
    simply be dropped: it fixes the TP-Partial grad race (garbage attention_norm grads
    in 15/36 runs without it, [Required trainer fixes](README.md#required-trainer-fixes-both-trainers) 2).
- **PG19 leg 9254817 (23:15:40Z):** 20B 16K (CP1, GAS 8, hook "pre" = 1032 syncs/step)
  ran 6-7 steps without a crash (base-DCP loads 136-159 s, normal again): the crash needs
  CP2 together with the device-wide sync, not the sync count alone.
- **Round 4 (user approved, submitted 23:47Z), 9255089, 12-24 00:15-00:55Z: cause
  identified.** `job_segv16b.sh`, 16 nodes, 4 steps per arm, `segv_bt3.so` (stays first
  in the signal chain via a re-install thread; records the original RIP, the caller
  return address at [RSP] and the object at RDI; tested on a deliberate bad jump). Arms:
  V3 production (pre); PS hook off + `titan_train_tpsync_stream.py` (current-stream
  synchronize only, the candidate fix); T1 hook off (second sample); S1 pre +
  `UR_L0_SERIALIZE=1`. V3 (ranks 104, 69) and S1 (ranks 84, 61) crashed after step 1; PS
  and T1 finished all 4 steps (their signal 11 came after "Training completed": the
  harmless exit-time teardown crash in `libigdrcl.so`, also seen in round 1). With the
  device-wide sync 3/3 crashed at the first boundary (P1, V3, S1); without it 0/3 (T0 6
  steps, T1 4, PS 4).
- **Native evidence.** Round 3 P1: segv_bt.so <- libze_intel_gpu +0x978ded/+0x978179
  (the Level Zero driver's own SIGSEGV handler, its USM page-fault manager, chaining on)
  <- `__restore_rt` <- **RIP = libc+0x1fdf00 = `main_arena+1024`** (libc .data, not
  code): the CPU jumped into glibc's malloc arena, a virtual call through a freed C++
  object whose vptr was overwritten by malloc free-list pointers. Round 4 (segv_bt3):
  the bad jump is a tail call inside `ur_loader::urEnqueueEventsWaitWithBarrierExt`
  (called from `ur_tracing_layer::urEnqueueEventsWaitWithBarrierExt+319`, libur_loader
  +0x64465f at [RSP]); the loader dispatches through the queue handle's DDI table, and
  the targets were 0x7, a heap address and `vtable for torch::CapturedTraceback+0x10`,
  i.e. the handle's memory had been freed and reused. `UR_L0_SERIALIZE=1` does not help,
  so it is a lifetime bug, not a concurrent-call race; the scale-dependent timing (never
  on 2 nodes) fits a race on a freed runtime object.

**From candidate to production (12-24):**
- **TP-race re-check (user 12:03Z), debug job 9257316, 12:10-12:44Z: the stream-level
  sync fixes the race.** `diagnostics/tpsync_stream_20261224/job_tpsync_stream.sh`
  repeats the 12-12 TP-sync test (`diagnostics/step1_inf_20261211/`) on 2 nodes (YaRN
  2B 16K, TP 2, FSDP 8, GBS 128 = GAS 16, 2 steps, HF init, `AGPT_GRAD_PROBE`
  rep_bits); summary `tp_sync_summary.py`. Arms P (no sync, must diverge), W (hook off +
  `titan_train_tpsync_stream.py`; the summary checks its banner), Q (pre). TP-partner
  divergence of attention_norm grads: P 5/5 runs (3-13 of 200 pairs per step), W 0/10,
  Q 0/3; Fisher P vs W p=3.3e-4 (P vs Q 0.018). No grad-norm events; all 18 runs
  finished 2 steps. Checked: every W run used the wrapper (banner, production hook not
  installed), every Q run installed "pre" on 16/16 ranks, the probe covered 16/16 ranks.
  Scope: 2B TP2 on 2 nodes. Still needed then: a new `fsdp_tp_sync` mode, the
  `prolong_serial` env switched to it, and a longer 16-node 20B 32K run before slots 10,
  11 return to `packed.slots`.
- **`pre_stream` mode (user ~12:50Z)** in both `torchtitan/tools/fsdp_tp_sync.py`
  copies (xpu_launcher and LongRoPE/runtime, still identical; backups
  `*.bak_20261224_prestream`): `torch.xpu.current_stream().synchronize()` before the TP
  redistribute instead of `torch.xpu.synchronize()`. Additive at first (production
  still set `pre`). CPU check `diagnostics/tpsync_stream_20261224/check_prestream_mode.py`
  (mocked XPU) in both copies: pre -> xpu.synchronize, pre_stream ->
  current_stream.synchronize, unset -> not installed, wait unchanged; grads that do not
  need the sync pass through.
- **Stream semantics.** The pre-submission review workflow (wf_bcf8d1c6-dd6) was
  aborted without findings (a reviewer's attempt to start a gloo process group on the
  login node was rejected), so torch 2.13 was read instead: `_get_grad_inner_tensor`
  runs from `unsharded_grad_data` in the grad-collection loop of
  `FSDPParamGroup.post_backward` (`_fsdp_param_group.py` ~616), before `foreach_reduce`
  and outside any `device_handle.stream(...)` context, i.e. on the autograd compute
  stream that produced the grads. A current-stream synchronize there orders the grad
  producer before the TP all-reduce on each rank, the same guarantee "pre" gave for the
  grad (consistent with 0/10 vs 5/5).
- **Round 5, 9257857, 16:39-17:38Z:** `job_prestream16.sh`, 16 nodes 1 h, production 32K
  commands with `AGPT_FSDP_TP_SYNC=pre_stream`, `AGPT_SKIP_NONFINITE=1`, base-DCP init,
  `segv_bt3.so`; arm Y (YaRN, ~27 min), then L (LongRoPE trainer + `LONGROPE_PROFILE`).
  - Y: mode installed; 7 steps (6 boundaries), **no SIGSEGV**, no NaN skip; the hook ran
    7224x before step 8 (= 1032 x 7, every TP-Partial norm grad synced). Losses/grad
    norms match (step 1 2.93464/1.0695 = leg 1; step 2 2.95202 vs 2.95201; step 6
    2.78835 vs 2.78824). Steps 5-7 took 171 s (tps 190-191) versus ~177 s with "pre".
  - L never started training: its log stops after the LR-scheduler warning at 17:07:16
    (production logs "Loading tokenizer" 0.2 s later), a startup hang right after Y was
    killed by `timeout` on the same nodes, like round 3 P2. No information on the
    LongRoPE trainer (its fsdp_tp_sync.py is identical and passed the CPU check).
  - Evidence on 16 nodes: device-wide "pre" crashed at the first step boundary in 8/9
    production attempts and 3/3 repros; current-stream sync passed 9 boundaries (round
    4 PS 3, round 5 Y 6).
- **Production switch (user ~18:20Z):** `prolong_serial.training_command` sets
  `AGPT_FSDP_TP_SYNC="pre_stream"` (backup `prolong_serial.py.bak_20261224_prestream_prod`);
  leg 9258076 (started 18:11:22) still ran "pre". Slots 10, 11 went back into
  `packed.slots` of both roots after 8, 9 (backups `plan.json.bak_20261224_readd32k`):
  9258076 computed the next lease from the old plan (224-232 nodes), and 32K first would
  have pushed out the 20B 16K slots (parents of the cumulative chains); with 256 nodes
  and 2B 128K done, 12-15 + 8, 9 + 10, 11 fill 256 exactly. The four 32K runs (PG19 and
  ProLong) had `stalls` 1-2 from the SIGSEGV, reset to 0
  (`result.json.bak_20261224_readd32k`, note `stalls_reset_20261224`). `FIRST_SAVE_STEP`
  became 10 at the same time ([Initialization and saves](#initialization-and-saves)).
  56 tests pass.
- **In production:** leg 9258329 (19:22Z) was the first on `pre_stream` (16K/64K/128K,
  no crash). Leg 9258592 (started 20:20:28Z, 256 nodes, slots 12-15, 8, 9, 10, 11, none
  idle) brought 32K back: both runs launched ~20:23, loaded HF (579/579), installed
  `pre_stream`, ran with `--checkpoint.first_save_step 10`. By 21:13Z YaRN 32K was at
  step 13 and LongRoPE 32K at step 14 (12-13 boundaries), **no SIGSEGV**, no NaN skip;
  both saved DCP step 10 (26 s / 53 s). YaRN matches the HF pre-test (step 10 2.85649
  identical, step 11 2.93068 vs 2.93069). This was also the first 16-node LongRoPE 32K
  run with `pre_stream`.

### NaN steps

- **Leg 2 (9253863, 12-23):** YaRN 20B 64K resumed from DCP 15; loss and grad norm were
  NaN from step 21 on (step 20: loss 2.790, grad norm 0.917). Status `failed`,
  nonfinite 21-34, so slot 12 was excluded from later legs. Its DCP 30 was written
  during the NaN steps; DCP 15 is the last good one. YaRN 2B 64K finished `clean` in
  the same leg.
- **PG19 leg 9254817 (end 12-24 00:11Z):** LongRoPE 20B 128K (slot 15) went NaN at step
  46 (step 45: loss 2.609, grad norm 0.266), the same pattern as YaRN 20B 64K at step
  21: both are TP4 runs with sudden NaN after a normal step.
  - Checkpoint loss: training continued through the NaN steps (`AGPT_SKIP_NONFINITE`
    was off, so NaN grads were applied) and saved step 50, a milestone;
    `purge_before_milestone` then deleted 15/30/45. LongRoPE 128K had only `step-0` and
    the NaN `step-50`: no good DCP left. YaRN 64K kept a good `step-15` (its `step-30`
    is from the NaN steps).
  - Guard options considered: `AGPT_SKIP_NONFINITE=1` (exists in both trainers: skips
    the optimizer update when the grad norm is non-finite) plus a `training_evidence`
    change so skipped steps do not mark the run failed; and/or stop the run at the first
    non-finite step before any save; and/or never purge older DCPs when the new
    milestone was written after a non-finite step.
- **NaN guard and recovery (user 12-24 ~03:10Z):**
  - `prolong_serial.training_command` sets `AGPT_SKIP_NONFINITE=1`: the trainer skips
    the optimizer update of a step with a non-finite grad norm and logs
    `NONFINITE_SKIP step=N`. `prolong_wave.training_evidence` no longer fails a run for
    skipped steps (`skipped_nonfinite_steps` in result.json); a non-finite step without
    a skip line, or more than `MAX_NONFINITE_SKIPS` (5) skips in one attempt, still
    fails it. New test `test_skipped_nonfinite_steps_do_not_fail_the_run`; 56 tests
    pass. Backups `*.bak_20261224_skipnonfinite`. ProLong got the same env when it
    resumed.
  - Recovered slot 12 (YaRN 20B 64K): NaN `step-30` moved to
    `poisoned/step-30.nan20261224`, resumes from step 15. Slot 15 (LongRoPE 20B 128K):
    NaN `step-50` moved to `poisoned/step-50.nan20261224` (15/30/45 had been purged),
    restarts from the seeded base `step-0`. result.json backups
    `result.json.bak_20261224_nanrecover`; `failed_slots` cleared in
    `summary-packed.json` (backup `.bak_20261224_nanrecover`). `core.checkpoints`
    ignores `poisoned/` (any other first-level `step-N` folder would still count).
- **PG19 legs 12-24 03:14-11:42Z:** `AGPT_SKIP_NONFINITE` skipped three single NaN
  steps (LongRoPE 128K steps 108 and 125, LongRoPE 16K step 117); the next step was
  normal each time (108 -> 109 loss 2.486; 117 -> 118 loss 2.636). The skip line shows
  `local_loss_finite=True` with all 579 local grads non-finite on the logging rank: the
  NaN starts on some rank in forward/backward and spreads through the collectives.
  Transient, not data (YaRN 64K redid steps 16-21 from DCP 15 without a NaN).
- **Backward NaN study (12-27):** log scan of PG19 + ProLong: 32 independent
  `grad_norm=nan` events. 18/18 replayed steps (same data, next leg) were finite; the
  grad norms before were normal; loss finite on every rank, all 579 local grads NaN
  after the reductions; both `pre` and `pre_stream`; no node in more than 3 of 30 NaN
  legs. Rate ~0.8% of steps for 20B CP4 (64K/128K), ~0.1% for 20B CP1/CP2, rare for 2B.
  Not data, not divergence, not one bad node; the origin is not in the logs.
- **Tracing (user 12-27: trace it).** `plan.json` `grad_diag_runs` (new,
  `prolong_wave.grad_diag_runs()`, YaRN runs only because `tools/grad_diag.py` exists
  only in the xpu_launcher trainer) sets `AGPT_GRAD_DIAG=1` and
  `AGPT_GRAD_DIAG_DIR=<run>/grad_diag<attempt suffix>` for those runs. The ProLong root
  first traced `yarn/20b_independent_131072` (~0.25 events per leg). The tool calls
  `torch.xpu.synchronize()` once per step at flush. Analysis:
  `diagnostics/nan_graddiag_20261227/find_nan_origin.py <grad_diag dir>`. Backups
  `*.bak_20261227_graddiag`; 58 tests pass.
- **First capture (leg 9275185, YaRN 20B 128K step 395):** forward finite everywhere;
  one TP group (ranks 212-215 on x4214c7s1b0n0) had the grad of the final `norm` output
  and its local `lm_head` weight grad (`rs_in`) NaN first, i.e. at the very start of
  backward (loss -> `lm_head`); the other 508 ranks were clean until the FSDP
  reduce-scatter of `lm_head` grads (`rs_out`). Not attention, not CP comms, not FSDP
  (it only spread it). That node was in two other legs without NaN.
  **User 12-28:** `tools/grad_diag.py` (xpu_launcher) also watches `lm_head` (the
  model's output projection; the tool only knew `output`; backup
  `grad_diag.py.bak_20261228_lmhead`) to split loss backward from the `lm_head` matmul,
  and the trace moved to `yarn/20b_independent_65536` (YaRN 128K finished; backup
  `plan.json.bak_20261228_diag64k`).
- **Second capture (leg 9276140, YaRN 20B 64K step 316):** again one TP group (ranks
  232-235, another node, x4614c0s3b0n0); first non-finite record = `bwd lm_head`, the
  logits gradient made by the fused cross-entropy backward, while the forward logits
  (amax 23-29) and the loss were finite. That backward has no collectives: it computes
  `(onehot correction + exp(saved log_probs)) * grad_output` per rank, so 4 TP ranks
  failing together points at the saved log_probs (overwritten between forward and
  backward) or grad_output.
- **Backward loss check (user 12-28 18:40Z):** `AGPT_LOSS_DIAG` gained a backward check
  (xpu_launcher `tools/loss_diag.py` + `components/loss.py`, backups
  `*.bak_20261228_lossbwd`, patch
  `diagnostics/nan_graddiag_20261227/patch_lossdiag_bwd.py`): an order-independent bit
  checksum of log_probs when saved and again in backward (`saved_changed`), plus
  non-finite counts of log_probs, grad_output and the logits grad, written as
  `phase: bwd` lines in `<run>/loss_diag/` with a `LOSSDIAG_BWD` warning. CPU check:
  loss and grads bit-identical with the diag on, and a silent overwrite of the saved
  tensor is flagged. `grad_diag_runs` also sets `AGPT_LOSS_DIAG=1` (backup
  `prolong_wave.py.bak_20261228_lossdiag`); 58 + 16 tests pass.
- **User 12-29 13:50Z: keep tracing until the cause is found.** YaRN 20B 64K reached 400
  (leg 9280197) without another NaN, so nothing was traced any more.
  - `grad_diag_runs` now also lists `yarn/20b_shared_16384`,
    `yarn/20b_cumulative_65536` and `yarn/20b_cumulative_131072` (ProLong root) and, as
    a new key, `yarn/20b_cumulative_65536` and `yarn/20b_cumulative_131072` (PG19 root);
    backups `plan.json.bak_20261229_diagall`. Chain stages pick it up because
    `chain_slot()` trains through `train()` with its own root's plan.
  - CP2 stages (20B 32K, 20B cumulative 32K) get the loss check only:
    `GradDiag.flush()` calls the device-wide `torch.xpu.synchronize()` once per step,
    the call that crashed 20B CP2 under `pre`, while loss_diag only waits on the current
    stream. New plan key `loss_diag_runs` (`prolong_wave.loss_diag_runs()`, YaRN only;
    sets `AGPT_LOSS_DIAG=1` without `AGPT_GRAD_DIAG`): ProLong
    `yarn/20b_independent_32768`, `yarn/20b_cumulative_32768`; PG19
    `yarn/20b_cumulative_32768` (backups `plan.json.bak_20261229_lossonly`,
    `prolong_wave.py.bak_20261229_lossonly`, `test_prolong_wave.py.bak_20261229_lossonly`).
  - Analysis of a loss-only run: `find_nan_origin.py <run>/loss_diag [step]` lists every
    flagged record (backup `find_nan_origin.py.bak_20261229_lossonly`).
  - Not traced: LongRoPE runs (no `tools/grad_diag.py` and no backward loss check in
    its trainer).
  - Cost, YaRN 64K traced vs LongRoPE 64K untraced in the same legs: tps within 1-2%;
    ~0.75 GB of `grad_diag` per 256-rank leg. 37 + 53 tests pass.

### ProLong load and data-fetch speed

- **ProLong leg 1 (9254638, 20:48-21:48Z):**
  - No deadlock (corrected 21:30Z): the four new 20B 64K/128K runs (base-DCP `step-0`
    seed) spent **~1,241 s in the base-DCP load** (20:54:30 -> 21:15:15; all four
    finished within 3 s of each other, i.e. a shared bottleneck), versus 129-195 s for
    the same stages in PG19 leg 1. Nothing is logged during a load, which looked like a
    hang at 21:13; per-rank `/proc` showed slow Lustre reads (`cl_sync_io_wait`,
    `filemap_fault`, ~90 GB read per rank: the base DCP stores whole tensors, so every
    rank reads all 83 GB). The later gdb/faulthandler stacks (reduce-scatter, CP
    `all_to_all`) were taken after 21:15 during normal training (rank-0 structured logs:
    64K steps 190-230 s, 128K 140-200 s). With a 20 min load, no 20B 64K/128K run
    reaches its first save (step 15) in a 1 h leg, so each leg would restart from
    step-0 and make no saved progress.
  - 20B 32K (HF init) crashed with the same SIGSEGV after step 1 (9/9 attempts).
  - End state (21:43Z): successor qsub refused as intended (`submission_error`:
    per-user Q limit), ProLong stopped, all slots pending. Saved DCPs only for 2B 16K
    (YaRN 30, LongRoPE 15) and 2B 32K (15). No 20B run saved (64K reached step 7-8,
    128K step 10). 2B 64K/128K reached steps 11 / 6 only: ~8 min/step for 2B 128K
    versus ~2.2 min/step in PG19 (24 steps per leg), and 20B 64K 190-230 s/step versus
    166 s. ProLong steps are slower, much more so for the small model, which points at
    data loading (247 GB Arrow cache on Lustre) as well as the slow first load. Even
    without the load problem, 2B 64K/128K on 4 nodes would not reach step 15 in a 1 h
    leg at this speed.
- **Base-DCP load study, debug job 9254784 (2 nodes, 21:34-21:48Z):**
  `diagnostics/prolong_dcpload_slow_20261223/job_dcpload.sh` runs the ProLong 20B 32K
  command on 16 ranks from the base DCP (1 step, `--checkpoint.load_only`), cold then
  warm, sampling per-node `/proc/<rank>/io`. Baseline with PG19 data in the same
  layout: 9253847 cold 98.8 s, warm 46.8 s. `pystack-*.txt` there are the 21:25Z stacks
  (normal training, see the correction above).
  - Result: ProLong base-DCP load cold 110-163 s, warm 42-43 s (PG19 46.8 s); dataset
    preparation 97 s. Per node, a cold load read 98 GB from storage (83 GB DCP plus
    Arrow etc.) and 675 GB through the page cache (8 ranks x the whole DCP); warm read
    0 GB from storage. Nothing ProLong-specific slows the load: the 1,241 s in leg
    9254638 was contention at scale (192 nodes x ~98 GB = ~19 TB from 16 files on 8
    OSTs, plus 2,048 ranks reading the 247 GB Arrow cache and the 32K HF loads; PG19 leg
    1 moved the same base-DCP volume in 2-3 min, so the file-system load at the time
    also mattered).
  - Remedies weighed: restripe the base DCP over many OSTs (one 83 GB copy), re-convert
    it into small chunks so each rank reads only its slices, and/or a first save at
    step 5 (`FIRST_SAVE_STEP`) so a slow first leg still leaves a DCP. The early first
    save was chosen ([Initialization and saves](#initialization-and-saves), 12-25).
    This job ran one step, so ProLong per-step slowness (data path) needed its own
    measurement.
- **ProLong step slowness = data fetch (12-25).** Structured logs, rank 0: 2B 128K
  `fetching_batch` 139-251 s/step (PG19 4-10 s), fwd_bwd ~106 s in both; 2B 64K
  36-630 s (PG19 ~2 s); 2B 16K 8-310 s (PG19 0.5 s). In 9254784 (2 nodes) the 20B 32K
  fetch was 9.2 s cold and 0.5 s warm, so tokenizing is not the cost.
  - Cause: `load_text()` returns a map-style Dataset shuffled by an index mapping, so
    each row is one `_getitem`: a random, GIL-held read in the 247 GB mmapped Arrow
    cache on Lustre (cold 3.5-54 ms/row, warm 0.11 ms). The mix averages ~1.7K
    tokens/row (40.2M rows), against ~70K for PG19 books, so a 128K sequence needs ~100
    rows instead of ~2. Each row also reads all 8 columns (the trainer uses only
    `text`): ~1.9 major faults and ~0.5 MB from storage per row of ~3 KB text.
  - Login-node probe (`diagnostics/prolong_fetch_slow_20261225/fetch_bench.py`):
    production path 40-50 ms/row = 118-164 s fetch per 2B 128K step; text column only
    27 ms/row; text + 16-thread page-cache prefetch 4 ms/row (13 s/step); warm 0.9
    ms/row.
  - Debug-queue measurement (job 9261382, `job_fetch.sh`, 2 nodes, 16 readers, fresh
    rows worth one 2B 128K step = 2.1M tokens per reader; median/worst):

    | arm | ms/row | fetch per 2B 128K step | storage reads |
    |---|---|---|---|
    | S production path (all columns) | 39.7 / 42.5 | 59 / 67 s (95% row reads, 3 s tokenize) | 1.68 faults, 0.52 MB per row |
    | S1 same, one reader | 42.8 | 43 s | |
    | E `HuggingFaceTextDataset` itself | 34.0 / 36.6 | 48 / 60 s | |
    | T text column only | 24.8 / 27.3 | 29 / 38 s | 0.81 faults, 0.41 MB |
    | P16 text + 16-thread prefetch | 4.8 / 7.2 | 6 / 8 s | |
    | P64 text + 64-thread prefetch | 4.9 / 5.9 | 7 / 8 s | |
    | W warm (page cache) | 1.9 / 3.6 | 3 s | 0 |
    | G PG19 production path | 196 / 311 | 4 / 5 s | |

    On 256-node legs the same path took 139-251 s (Lustre contention, 2-4x).
- **Fast fetch (user 12-25), both trainers' `text_datasets.py`** (backups
  `*.bak_20261225_fastfetch`, patch script
  `diagnostics/prolong_fetch_slow_20261225/patch_fastfetch.py`):
  - `_load_prolong_dataset` keeps only `text` (`select_columns`); `load_text()` itself
    is unchanged.
  - `_RowPrefetcher`: 16 daemon threads fault the text bytes of the next 4,096 rows
    (`PROLONG_PREFETCH_ROWS`, ~2.5 steps of 2B 128K) into the page cache with
    `ctypes.memmove` (no GIL). The iterator still reads every row itself; state, rows
    and order are unchanged. ProLong only (PG19 untouched).
  - `AGPT_PROLONG_FAST_FETCH=0` restores the old path (A/B and rollback).
  - Checks: unit test `test_prolong_fast_fetch_keeps_rows_order_and_resume` (84 tests
    pass). Real data, login node: 8 x 128K sequences at three offsets,
    tokens/positions/labels/state identical; cold 2.0-3.9 s (new) vs 31.2 s (old).
  - Training A/B in the debug queue: job 9261534 (`job_verify.sh`, prod 2B 128K layout
    on 16 ranks, 5 steps, page cache dropped before each arm), both exit 0, no
    prefetch warnings:

    | per step (2-5) | fast fetch (B_new) | old path (A_old) | PG19 prod |
    |---|---|---|---|
    | fetch | 4.0 s | 61.5 s | 4-10 s |
    | step | 108.1 s | 165.9 s | ~111 s |
    | fwd_bwd | ~104 s | ~104 s | ~106 s |

    Step-1 loss identical (8.12170); step-1 grad norm 8008.9 vs 7961.2 (0.6%) and later
    losses drift, i.e. the known XPU attention-backward kernel noise ([TP4 run-to-run
    differences](#tp4-run-to-run-differences-2026-12-2122-closed-without-a-fix)),
    amplified by grad norms in the thousands. The data was identical: on the login
    node, old and new iterators gave the same 80/80 sequences (5 steps x 16, DP 1 from
    sample 0) and both read 7,210 rows.

## Before 2026-12-23 (state on 2026-12-17)

Superseded by the log above; kept for the decisions and numbers it records.

The live chain is `experiments/pg19_capacity_4x16_400_20261213`. It runs PG19 at
400 steps per stage, for both methods and both sizes. Slot 2g is YaRN and slot
2g+1 is LongRoPE. Since 2026-12-17 every unfinished slot runs in packed prod jobs
(see [README, packed jobs](README.md#packed-jobs-prolong_wavepy-root-run---packed)); capacity groups no longer run these slots.

| Group | Stage | Slots (nodes each) | State |
|---|---|---|---|
| g0 | 2B 16K shared, then 2B 32K cumulative | 0, 1 (4) | 16K done. 32K resumes from YaRN step 375 / LongRoPE step 321 (`result.json` reset after the 4 h stop; backups `result.json.bak_20261216_g0repair`) |
| g1 | 2B 32K independent | 2, 3 | Done 2026-12-14 |
| g2 | 2B 64K independent | 4, 5 (4) | Resumes from step 320 / 315 |
| g3 | 2B 128K independent | 6, 7 (4) | Resumes from step 180 / 180 |
| g4 | 20B 16K shared (parent of the 20B cumulative chain) | 8, 9 (16) | Starts in packed leg 1 |
| g5 | 20B 32K independent | 10, 11 (16) | Starts in packed leg 1 |
| g6 | 20B 64K independent | 12, 13 (32) | Starts in packed leg 1 |
| g7 | 20B 128K independent | 14, 15 (64) | Starts in packed leg 1 |

**Packed leg 1:** job 9222847 (`prod`, routed to `small`; 288 nodes, 12 h;
recorded in `submissions-packed.tsv`). All 14 slots start at once (280 nodes, 8
idle). The plan sets `packed.nodes` to 256, so successors ask for 256 nodes:
the 2B slots should end in leg 1 (g3 needs ~6.5 h), and the eight 20B slots need
exactly 256. If a 2B slot is still pending after leg 1, it starts first in leg 2
and the 16K slots wait for backfill. Plan backup: `plan.json.bak_20261217_packed288`.

**6 h duplicates (2026-12-22, user decision):** after ~124 h in the queue
("conflict with reservation or top job"), 6 h copies of both leg-1 jobs were added:
9249460 (PG19) and 9249461 (ProLong, no `afterok`; the cache guard still applies). The
12 h jobs 9222847/9223158 stay queued to keep their age, because a site hook refuses a
`qalter` of walltime. Whichever job of a pair starts first runs leg 1, and the other is
qdel-ed. A late starter is also refused by `packed.lock` or by the `next_job` check.
`packed.walltime` is now `06:00:00` in both roots and in the combined coordinator
(backups `plan.json.bak_20261222_walltime6h`). Trade-off: PG19 20B needs ~4 legs of 6 h
instead of 2 of 12 h (~+10% node-h, a 20B load per leg). A 6 h leg saves two DCPs only
while 20B 32K stays <= ~200 s/step (pre-test 177). Above that, return to 12 h. The small
queue ranks jobs by eligible_time^2 / walltime^3 (walltime floor 6 h), so the new jobs
match the old ones' priority only after ~68 h; the gain is backfill fit.

**Projection from the pre-test speeds:**
- Leg 1 reaches step 310 (128K), 230 (64K), 225 (32K) and 230 (16K).
- Leg 2 finishes 128K at ~3.6 h, 16K at ~8.75 h, 64K at ~8.8 h and 32K at ~9.3 h.
- 32K is the tightest: two legs hold while s/step stays <= 205 (pre-test 184.5,
  11% headroom). Total ~5,860 node-h.
- The earlier 256-node layout (2B in leg 1, 16K backfilled) needed three legs:
  the second 16K slot could only start when g3 freed its nodes at ~6.7 h.

**Held capacity jobs cancelled (2026-12-17, user decision):** 9208488 (g2), 9208489
(g3), 9208490 (g5) and the 20B YaRN 128K stability test 9208527
(`experiments/pg19_20b128k_stability_20261214`). A capacity group refuses packed
slots, so they could not train.

**Resume check:** the pre-test did not resume a 20B DCP at 64/32/16 nodes. Job
9222851 (debug-scaling, 144 nodes, 1 h) was meant to check it, but the user
cancelled it on 2026-12-17 in favour of the combined-job pre-test 9223681, so
PG19 packed leg 2 is the first 20B resume at 32/64 nodes.

Next steps:

1. When 9222847 starts, compare the leg-1 s/step with the projection.
2. Delete the pre-test root's 20B DCPs (~2.8 TB) and the 20B measurement
   checkpoints (~1.6 TB), after asking.
3. ProLong stage on the sww 64K+512K mix (implemented 2026-12-17; see [README, Data](README.md#data)):
   - Conversion job 9223000 converted all 1,408 files in 15 min; job 9223103 reran
     `finalize` with the overlap step (36 whitespace duplicates moved, exact overlap 0;
     final: 40,210,071 training documents, 63.88B aGPT tokens, 406,132 test rows).
     Cache job 9223157 (capacity, 1 node) and ProLong packed prod job 9223158
     (288 nodes, afterok on the cache job) were submitted 2026-12-17 15:47Z.
     When `finalize` passes, `setup_prolong_swwmix.sh` creates
     `experiments/prolong_swwmix_4x16_400_20261217` and submits its 1-node HF cache
     job (ID in `cache-job`). 9223157 went to capacity and started 15:53Z before the
     switch; the build takes about 13 min on one node (about 53k rows/s, 1,408 large
     files; the old 314,796-file conversion took 2 h 36 min), so `setup_prolong_swwmix.sh`
     now submits it to **debug, 1 node, 1 h** (user decision 2026-12-17).
   - The new root copies the old target's schedule (400 steps x 4,194,304 tokens,
     8x2 groups, milestone_count 8) and adds `data_path` and a packed prod plan.
   - ProLong training for 2B and 20B, YaRN and LongRoPE, runs in packed **prod**
     jobs (user decision 2026-12-17): 288 nodes, 12 h. 2B 8 x 4 nodes plus 20B
     2x64 (128K), 2x32 (64K), 2x16 (32K), 2x16 (16K), all 16 slots at once.
     `setup_prolong_swwmix.sh` submits it right after the cache job with
     `depend=afterok:<cache job>` (user decision 2026-12-17; ID in `packed-job`).
     `run --packed` also refuses to start before the cache is ready.
   - The cache job is required: every rank loads the data, so without the cache
     a leg would first build ~250 GB of Arrow while all its nodes wait.
   - Obsolete: the old target `prolong_capacity_4x16_20261125` (old data, old
     cache) and the PG19 `on_success` handoff. Packed jobs never hand off.
4. Cumulative chains for PG19 and ProLong (user decision 2026-12-17; see
   [README](README.md#cumulative-chains-and-the-combined-job)): 2B cumulative 64K -> 128K and
   20B cumulative 32K -> 64K -> 128K, both methods, both roots. The 2B chains run
   on idle hosts of each root's packed legs (user decision 2026-12-17; expected in
   leg 2 after 20B 128K ends); the 20B chains run in one prod job of the minimum
   256 nodes, submitted automatically when both roots' packed legs are finished. Pending checks before then: parallel-search smoke
   9223651 (rerun of 9223509 after the IPC-path fix) and the combined-job pre-test 9223681.
5. Prepare PPL evaluation. It needs DCP->HF export of the milestones, the held-out
   ProLong PPL corpus (`../llm_evaluation/job_prolong_ppl_corpus.sh`), and eval
   script updates for the new roots and for 20B.

## Controller validation (pre-tests and checks)

### Packed jobs

- **Crash-resume pre-test** passed 2026-12-20 (job 9240791, debug-scaling 32 nodes; scratch root
  deleted 2026-12-21, summary kept in `diagnostics/crash_pretest_20261220/result-9240791/`):
  one rank SIGKILLed at step 55 of YaRN 2B 16K was relaunched in 3 s on the same
  hosts from DCP 50 (step 51 loss/grad norm identical); a second kill left it
  pending with `stalls 2`; a kill at step 10 of 2B 32K (no DCP) restarted from
  scratch (step-1 loss identical), saved DCPs 50/100/150 and ended `resume_pending`
  at the deadline. A SIGSEGV sent with `kill` does not stop a rank (caught by a
  runtime handler), so simulate rank death with SIGKILL.
- **Pre-test:** `experiments/pg19_packed_pretest_20261216`, job 9218468
  (debug-scaling, 144 nodes, 1 h, dry successor), passed 2026-12-17.
  - 2026-12-21: this and the other test roots (20B measure, 128K CE/chunked CE,
    load test, cumulative pre-test, DCP-init equivalence; ~5.7 TB of DCPs) were
    deleted. Their logs, `result*.json` and summaries are in
    `diagnostics/testdata_archive_20261221/<root>/`.
  - Slots launched as planned: YaRN 20B 128K (64 nodes), 64K (32), 32K (16),
    LongRoPE 20B 16K (16), both 2B 16K slots (4 each). LongRoPE 20B 128K stayed
    deferred.
  - All six ended at the deadline as `resume_pending` (exit 75), no failures, no
    nonfinite steps, TP sync on every rank; the dry successor was recorded.
  - Not exercised: backfill, and 20B DCP resume at 32/64 nodes (job 9222851).
  - Summary: `diagnostics/packed_pretest_20261216/analyze_pretest.py ROOT` (venv Python).


### Cumulative chains

- **Estimates** (pre-test speeds; 32K/64K at 64 nodes not yet measured): 20B
  YaRN chain ~34 h, LongRoPE ~37 h with parallel search; 2B chains ~4.5-5.5 h at
  64 nodes (2B at 64 nodes not measured); about 4 legs of 256 nodes after both
  roots finish.
- **Checks:** `test_cumulative_chain` (20 tests). Smoke 9223651 passed: generation
  0 in parallel equals the sequential scores exactly (max |dNLL| 0.0) for 2B and 20B.
  Pre-test 9223681 failed on the HF load (see above); rerun 9225184 starts from a
  stand-in 20B 16K DCP. Equivalence test (debug, 2 nodes): YaRN 2B cum 32K
  from the HF export vs from the DCP must give identical step losses
  (`diagnostics/cumulative_20261217/dcp_init_equiv.py`). 9225176: HF run 10 steps
  (HF load 114 s, step-1 loss 2.72011); the DCP run hit the seeding-order bug
  (fixed, backup `prolong_wave.py.bak_20261217_seedorder`); DCP rerun 9225546. Smoke 9223509 (debug, 2 nodes):
  generation 0 of the 2B and 20B cum 32K searches in parallel versus the earlier
  sequential scores (`diagnostics/cumulative_20261217/`, scratch
  `experiments/search_parallel_smoke_20261217/SUMMARY.json`; first try 9223509
  failed on vLLM's ZMQ IPC path length under mpiexec, fixed with
  `VLLM_RPC_BASE_PATH=/tmp`, rerun 9223651). Pre-test 9223681
  `experiments/cumulative_pretest_coord_20261217` (debug-scaling, 64 nodes, 1 h,
  dry successor): chain 19 trains 20B cum 32K at 64 nodes in the combined
  controller, starting from the verified 2026-11-21 20B 16K model (stand-in
  parent; profile reused from `pg19_longrope_seeded`).
- Backups: `*.bak_20261217_cumulative` (prolong_wave.py, search.py,
  job_prolong_wave.sh, both root plans, README); `*.bak_20261217_chainsmain`
  (prolong_wave.py, both root plans, README) before moving the 2B chains into
  the packed legs.


## TP4 run-to-run differences (2026-12-21/22, closed without a fix)

Investigated after the crash pre-test showed ~1% step-1 grad-norm spread at 2B 32K TP4.
Production is unchanged. Evidence: `diagnostics/tp4_gradnorm_20261221/` (job 9243386)
and `diagnostics/tp4_followup_20261221/` (jobs 9244546, 9244954).

- **Kernel noise (harmless, every setup including TP2).** The XPU fused-attention
  backward gives a slightly different `dq` each run (~2e-4 relative), and the attention
  weight-grad GEMMs vary too. The FFN path is deterministic. The 1-2% spread at 16-node
  32K TP4 is this noise amplified by that step-1 batch; syncing collectives does not reduce it.
- **16K TP4 forward race (not fixed).** At 2B 16K TP4 on 4 nodes, the step-1 loss
  differed in 10/30 runs (up to 1e-4 relative; `lm_head` grad shards up to 13%), and a
  device sync around every TP collective made it 0/30. It does not reproduce in isolation:
  the XCCL collectives and the forward kernels are deterministic on their own. The
  narrowing test (9244954) was inconclusive because the baseline hit only 1/27, so the
  side (input/output) and the collective are unknown. 32K TP4 never showed it. The 20B
  16K stage uses this layout (TP4, CP1).
- **Residual `attention_norm` TP-partner divergence.** It appears only when the
  diagnostic collective syncs are on: 10/162 runs against 0/57 without them (p=0.046).
  Each time one `layers.N.attention_norm.weight` differs between TP partners by 1e-4 to
  1e-2 relative. It also appears with all-gather-only or reduce-scatter-only syncs, so the
  extra syncs probably shift timing and expose a leftover race on that grad path. Production
  runs have no such sync and showed 0/57.
- **Test-only tooling:** `tp_coll_sync.py` (`AGPT_TP_COLL_SYNC=pre|post|prepost`,
  `AGPT_TP_COLL_SYNC_OPS`) is installed only by the `titan_train_collsync.py` wrapper;
  the measured cost is about 1% at 16K TP4 on 4 nodes. Full summaries: `run-9244546/SUMMARY.txt`,
  `run4c-9244954/SUMMARY_full.txt`, `run4c-9244954/TPDIV_DETAIL.txt`.

