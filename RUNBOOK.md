# RUNBOOK: final rerun for Bab IV and the appendix

Started 2026-12-10, 21:26 WIB. Goal: rerun the final model and its ablations from scratch, on two kinds of
hardware, as the single source of the numbers in Bab IV and the appendix.

## 1. Locked decisions

- **Final model (locked):** ResNet-34 ImageNet + strong augmentation + logit adjustment tau = 1 + temperature
  scaling + DGCP conformal prediction (alpha = 0.10, groups {0}, {1}, {2,3,5}). 3 seeds (42, 1337, 2026), 50 epochs.
- **Thesis title (approved, pending supervisor):** "Pengembangan Model Klasifikasi Ordinal Skor Erosi Sharp/van der
  Heijde Berbasis Deep Learning dengan Penyeimbangan Kelas dan Prediksi Konformal pada Citra Radiografi Sendi
  Tangan Artritis Reumatoid".
- **Selection rule:** no choice is made on the test split. The ablations only explain the locked model.
- **Code:** all runs use commit `6a67e37` (main). The main working tree is not changed while the runs go.
- **Statistics:** paired patient-level bootstrap, 2,000 resamples, seed 0; Holm correction per comparison over the
  7 benchmark metrics (QWK, MAE, BACC, ACC, W1-ACC, P/N-SEN, P/N-ACC).

## 2. Runs

| ID | What it answers | Override | Colab (L4) | RTX 3060 |
|---|---|---|---|---|
| R0 | Final model | none | `done_colab_final` | `done_rtx_final` |
| R1 | Effect of logit adjustment | `train.logit_adjust_tau=0` | `done_colab_abl_tau0` | `done_rtx_abl_tau0` |
| R4 | Strong vs base augmentation | `augment=base` | `done_colab_abl_augbase` | `done_rtx_abl_augbase` |
| R7 | Augmentation vs none | `augment=none` | `done_colab_abl_augnone` | `done_rtx_abl_augnone` |
| R3 | Pretraining vs scratch, benchmark-like (200 epochs) | `backbone.pretrained=none train.epochs=200` | `done_colab_abl_scratch_e200` | `done_rtx_abl_scratch_e200` |

All runs: `evaluate.n_boot=2000`. Folder names get a `yymmddHHMMSS_` prefix.

R3 separates the gap between R0 and the published benchmark (Yang et al., 2026, Table 4: ResNet from scratch,
200 epochs, ordinal BCE, no balancing) into a pretraining effect (R0 vs R3) and a recipe effect (R3 vs benchmark).

**Main run for the thesis:** `done_colab_final` (L4). The RTX runs are the cross-hardware replication.
**Fallback (decided 2026-12-10):** if Colab produces no complete final run (L4 allocation was refused with HTTP 503
at 21:45), `done_rtx_final` is the main run for Bab IV; the conformal variants are then `done_rtx_conf_*`, and the
Colab replication moves to later. No switch to another GPU type (A100, T4) without a new decision.

## 3. Execution

| Queue | Order | Status |
|---|---|---|
| Colab session `thesis` | R0, R1, R4, R7 | DONE: 2026-12-10 21:53 to 2026-12-11 01:12 (all exit 0) |
| Colab session `thesis2` | R3 (`done_colab_abl_scratch_e200`), starts when `thesis` ends | DONE: 2026-12-11 01:16 to 04:23 (exit 0) |
| RTX 3060 | R0, R1, R4, R7, R3 | DONE: 2026-12-10 21:26 to 2026-12-11 07:55 (all exit 0) |
| Post-run | starts when all three queues end | DONE: 07:55 to 08:02, ALL CHECKS PASSED |
| RTX conformal variants (by hand) | `done_rtx_conf_*` | DONE: 2026-12-11 22:18 to 22:23 |
| Colab figures (by hand) | figures of the 5 Colab-trained runs | DONE: 2026-12-11 evening (section 3, incident; section 8, step 6) |

All the runs finished, so the main run is `runs/261210215346_done_colab_final` (the fallback was not used).

- Colab allows one L4 session at a time, so the two Colab queues run one after the other, not in parallel.
  Each queue stops its VM when it ends (also on error), and retries a refused L4 allocation up to 6 times
  (5 min apart).
- Incident 21:38: the first R3 try never started ("job does not exist on the VM"): its first `colab exec` hung, and
  `colab_ctl` then stopped sending the job parameters. Fixed in `scripts/colab_ctl.py` (`_follow` keeps sending
  them until one call has run on the VM; PR #6, with a regression test), and R3 was queued again after VM1.
- Incident 21:28: the first L4 allocation for `thesis` was refused (`[vm1] UP FAILED`). The VM1 queue was
  restarted through `chain_vm1.sh` after the first R3 try ended; its first retry was refused again (21:45) and the
  second one got an L4 (21:53).
- Incident found on 2026-12-11: the 5 runs trained on Colab had **no figures**. Colab exports
  `MPLBACKEND=module://matplotlib_inline.backend_inline` to every process; without `matplotlib-inline` that makes
  `import matplotlib` raise, and the fail-soft figure step only printed `Warning: figures were not drawn`
  (`colab_vm1.log`, `colab_vm2.log`). Models, metrics and conformal results are not affected. The figures were
  drawn on the local PC from the fetched run folders and synced (section 8, step 6). Code fix: PR #5.
- Colab results sync to `gdrive:thesis-final-arch/runs/` after each seed; RTX results sync there too
  (`profile.sync.enabled=true`).
- Cost: about 2.7 compute units per hour on L4, about 20 units in all (balance 262).

Scripts and logs (gitignored): `runs/_launch_logs/`

| File | Content |
|---|---|
| `scripts/colab_vm1.sh`, `scripts/colab_vm2.sh`, `scripts/chain_vm1.sh`, `scripts/chain_vm2.sh` | Colab queues |
| `scripts/rtx.sh` | RTX queue |
| `scripts/postrun.sh`, `scripts/check_runs.py` | post-run steps (section 4) |
| `scripts/rtx_conf.sh` | conformal variants on the RTX final run (by hand, 2026-12-11) |
| `colab_vm1.log`, `colab_vm2.log`, `rtx.log`, `postrun.log`, `postrun_checks.md` | logs and checks |
| `rtx_conf.log`, `colab_figures.log` | logs of the steps run by hand |

The full command of every step is in section 8, so the logs and scripts are not needed to repeat the runs.

Progress: `tail -f runs/_launch_logs/rtx.log` (likewise for the others);
`uv run python scripts/colab_ctl.py status`.

## 4. Post-run steps (automatic, `postrun.sh`)

1. **Fetch** the `done_colab_*` folders from `gdrive:thesis-final-arch/runs/` into `runs/` (without checkpoints,
   `*.pt`, to save disk).
2. **Checks** -> `runs/_launch_logs/postrun_checks.md`:
   - every run has 3 seeds with `predictions.csv` and a `results.json`;
   - the GPU in each `env.json` (L4 for Colab, RTX 3060 for local);
   - reproducibility: `done_colab_final` must be bit-identical (test logits and `predictions.csv`) to the earlier
     L4 run `261208225503_final_colab` / `261209125758_final_colab_dgcp`, and `done_rtx_final` to
     `261208212207_final` / `261209125736_final_dgcp`.
3. **Compare** (paired bootstrap + Holm), per hardware: final vs R1, R4, R7, R3, and vs the benchmark ResNet and
   MedMamba -> `<final run>/compare/compare.{json,md}`. Also `abl_scratch_e200` vs the benchmark (recipe effect)
   -> `<scratch run>/compare/` (run by hand on 2026-12-11, missing from `postrun.sh`). Uses the `compare` command
   from PR #4 (run from the worktree `../thesis-final-repo-compare`; merged into main on 2026-12-11).
4. **Conformal variants** on the logits of the main run (`done_colab_final`, else `done_rtx_final`) (stages 5-6
   only, no training; `evaluate.n_boot=2000`). On 2026-12-11 the same 5 variants were also run by hand on the logits
   of `done_rtx_final` as `done_rtx_conf_*` (cross-hardware replication; `scripts/rtx_conf.sh`):

   | Run name (Colab / RTX) | Override | Answers |
   |---|---|---|
   | `done_colab_conf_marginal` / `done_rtx_conf_marginal` | `calibrate.grouping=marginal` | one threshold for all grades |
   | `done_colab_conf_mondrian` / `done_rtx_conf_mondrian` | `calibrate.grouping=mondrian_grade` | one threshold per grade |
   | `done_colab_conf_alpha05` / `done_rtx_conf_alpha05` | `calibrate.alpha=0.05` | 95% target coverage |
   | `done_colab_conf_alpha15` / `done_rtx_conf_alpha15` | `calibrate.alpha=0.15` | 85% target coverage |
   | `done_colab_conf_alpha20` / `done_rtx_conf_alpha20` | `calibrate.alpha=0.20` | 80% target coverage |

   The two hardware sets agree within 0.8 percentage points of marginal coverage. With alpha = 0.20 the marginal
   coverage is about 90%, not 80%, on both: grade 0 dominates the marginal value, while the grade >= 2 coverage is
   close to the target (80-82%). State this in the appendix so that it is not read as a calibration error.

## 5. After the post-run (manual, with review)

1. DONE: read `postrun_checks.md` (all 10 runs complete, GPUs as expected, both finals bit-identical).
2. Summarise the tables for Bab IV and the appendix from `compare.md`, `results.json` and the conformal variants.
3. DONE: PR #4 (`compare`), PR #5 (figures backend on Colab) and PR #6 (`colab_ctl.py` fix + this runbook)
   merged; #5 and #6 each come with a regression test.
4. DONE: README results section points to `done_colab_final` (the numbers were already the same) and gives the RTX
   replication.
5. DONE: conformal variants on the RTX final run (`done_rtx_conf_*`) and the figures of the Colab-trained runs.

## 6. Mapping to the thesis

| Thesis part | Source |
|---|---|
| Bab IV, main results vs benchmark (H1) | `done_colab_final`: `results.json`, `compare.md` (vs ResNet, MedMamba), figures |
| Bab IV, class balancing (H2) | compare: final vs `abl_tau0` |
| Bab IV, conformal prediction (H3) | `done_colab_final` conformal results; coverage per grade and per DGCP group |
| Appendix, augmentation | compare: final vs `abl_augbase`, `abl_augnone` |
| Appendix, pretraining vs scratch | compare: final vs `abl_scratch_e200`; `abl_scratch_e200` vs benchmark |
| Appendix, conformal variants and alpha | `done_colab_conf_*` |
| Appendix, reproducibility across hardware | all `done_rtx_*` vs `done_colab_*`, including `done_rtx_conf_*` vs `done_colab_conf_*` |
| Appendix, backbone (group A, A1a/A1b; RTX 3060) | `261210212642_done_rtx_final/compare/` (final vs `appx_rtx_convnext`, `appx_rtx_vit`), `.../cost/`, conformal from each run's `results.json`; summary in section 9.4 |
| Appendix, pretraining vs scratch (group A, A2) | as "pretraining vs scratch" above |
| Appendix, self-supervised pretraining (group A, A3) | not run here: new-slr RQ1 + literature (section 9.1) |
| Appendix, conformal score / output / calibration (group B) | `appx_{colab,rtx}_{cp_lac,cp_raps,cp_set,cal_none,cal_vector}` (`results.json`), `appx_*_cal_vector/compare/`; summary in section 11.4 |
| Appendix, ordinal head and class balancing (groups C, D; RTX 3060) | `261218004758_appx_rtx_corn_la/compare/` (final vs `appx_rtx_corn_la`, `appx_rtx_cornreg`), `261218032818_appx_rtx_cweight/compare/` (final vs `appx_rtx_cweight`, `appx_rtx_oversample`), conformal and ECE from each run's `results.json`, reference `261210224606_done_rtx_abl_tau0`; summary in section 12.4 |

Claims to state with care (from the earlier runs, after Holm): BACC and P/N-SEN beat both benchmark models;
QWK vs the benchmark ResNet does not survive Holm (raw p 0.049, p_holm about 0.2).

## 7. If something fails

| Problem | What to do |
|---|---|
| A Colab queue fails | First read section 10 (Colab is on hold since 2026-12-17). Check its log; release the VM with `uv run python scripts/colab_ctl.py stop -s <session>`; rerun only the missing runs with `run.resume=<folder>` |
| A Colab run did not sync | `rclone --config "$RCLONE_CONF" lsf gdrive:thesis-final-arch/runs/` |
| The RTX queue stops | Continue with `run.resume=<folder>` (finished seeds are skipped) |
| Disk full (`/data` had 11 GB free; about 9 GB on 2026-12-11) | Delete `model_best.pt` of the old runs that are no longer needed. A new git worktree run with `uv run` creates its own `.venv` (about 6 GB with torch): run the tests there with the main venv instead, `PYTHONPATH=src ../thesis-final-repo/.venv/bin/python -m pytest` |
| A run on Colab has no figures | Draw them locally: `uv run python -m thesis_final figures --run runs/<folder>`, then copy `figures/` to the remote (section 8, step 6) |
| Reproducibility check fails | Do not use the new runs yet; compare `env.json` (versions, GPU) of the old and new run |

## 8. Every command that was run

All commands run from the repo root `/data/Smart-X/thesis-final-repo` on commit `6a67e37` (main). They need the
variables from `.env` (`RCLONE_CONF`, `THESIS_FINAL_REMOTE` = `gdrive:thesis-final-arch`, Colab credentials):

```bash
set -a; source .env; set +a
```

Each queue was a bash script started in the background with its output written to its log, for example
`bash runs/_launch_logs/scripts/rtx.sh > runs/_launch_logs/rtx.log 2>&1 &`. The scripts are kept in
`runs/_launch_logs/scripts/` (gitignored). The commands below are what they ran, written out.

### Step 1. RTX 3060 queue (`rtx.sh`, 2026-12-10 21:26 to 2026-12-11 07:55)

Every run syncs to the remote after each seed.

```bash
uv run python -m thesis_final run profile=gpu profile.sync.enabled=true run.name=done_rtx_final evaluate.n_boot=2000
uv run python -m thesis_final run profile=gpu profile.sync.enabled=true run.name=done_rtx_abl_tau0 evaluate.n_boot=2000 train.logit_adjust_tau=0
uv run python -m thesis_final run profile=gpu profile.sync.enabled=true run.name=done_rtx_abl_augbase evaluate.n_boot=2000 augment=base
uv run python -m thesis_final run profile=gpu profile.sync.enabled=true run.name=done_rtx_abl_augnone evaluate.n_boot=2000 augment=none
uv run python -m thesis_final run profile=gpu profile.sync.enabled=true run.name=done_rtx_abl_scratch_e200 evaluate.n_boot=2000 backbone.pretrained=none train.epochs=200
```

### Step 2. Colab queue VM1, session `thesis` (`colab_vm1.sh`, started again by `chain_vm1.sh`)

```bash
C="uv run python scripts/colab_ctl.py"
# get an L4; up to 6 tries, 5 min apart; on a refusal: $C stop -s thesis; sleep 300
$C up -s thesis --gpu L4
$C run -s thesis --job done_colab_final       -- run profile=colab run.name=done_colab_final evaluate.n_boot=2000
$C run -s thesis --job done_colab_abl_tau0    -- run profile=colab run.name=done_colab_abl_tau0 evaluate.n_boot=2000 train.logit_adjust_tau=0
$C run -s thesis --job done_colab_abl_augbase -- run profile=colab run.name=done_colab_abl_augbase evaluate.n_boot=2000 augment=base
$C run -s thesis --job done_colab_abl_augnone -- run profile=colab run.name=done_colab_abl_augnone evaluate.n_boot=2000 augment=none
$C stop -s thesis   # always, also on error (trap EXIT)
```

`chain_vm1.sh` waited until no `colab_vm2.sh` process was left (`pgrep -f colab_vm2.sh`, checked every 60 s), then
started `colab_vm1.sh`.

### Step 3. Colab queue VM2, session `thesis2` (`colab_vm2.sh`, started by `chain_vm2.sh` after VM1)

```bash
$C up -s thesis2 --gpu L4   # same retry loop as VM1
$C run -s thesis2 --job done_colab_abl_scratch_e200_r2 -- run profile=colab run.name=done_colab_abl_scratch_e200 evaluate.n_boot=2000 backbone.pretrained=none train.epochs=200
$C stop -s thesis2
```

The first try (job `done_colab_abl_scratch_e200`, 21:38) never started on the VM (section 3, incident 21:38). The
job name `..._r2` belongs to the second try. `chain_vm2.sh` waited until no `chain_vm1.sh` or `colab_vm1.sh` process
was left before it started `colab_vm2.sh`.

### Step 4. Post-run (`postrun.sh`, started when no queue process was left; 07:55 to 08:02)

```bash
PY=.venv/bin/python
CMP_SRC=../thesis-final-repo-compare/src   # the compare command, PR #4 (merged since: drop PYTHONPATH)

# 4.1 fetch every done_colab_* folder without checkpoints
for d in $(rclone --config "$RCLONE_CONF" lsf --dirs-only "$THESIS_FINAL_REMOTE/runs" | grep '_done_colab_'); do
  d=${d%/}; rclone --config "$RCLONE_CONF" copy --exclude "*.pt" "$THESIS_FINAL_REMOTE/runs/$d" "runs/$d"
done

# 4.2 completeness, GPU and bit-identity checks -> runs/_launch_logs/postrun_checks.md
$PY runs/_launch_logs/scripts/check_runs.py

# 4.3 compare (paired bootstrap, 2,000 resamples, seed 0, Holm), final vs the ablations and vs the benchmark
PYTHONPATH=$CMP_SRC $PY -m thesis_final compare --base runs/261210215346_done_colab_final \
  --vs runs/261210224545_done_colab_abl_tau0 runs/261210233405_done_colab_abl_augbase \
       runs/261211002233_done_colab_abl_augnone runs/261211011646_done_colab_abl_scratch_e200
PYTHONPATH=$CMP_SRC $PY -m thesis_final compare --base runs/261210212642_done_rtx_final \
  --vs runs/261210224606_done_rtx_abl_tau0 runs/261211000526_done_rtx_abl_augbase \
       runs/261211012446_done_rtx_abl_augnone runs/261211024354_done_rtx_abl_scratch_e200

# 4.4 conformal variants on the main run's logits (stages 5-6 only)
base=runs/261210215346_done_colab_final
for v in "done_colab_conf_marginal calibrate.grouping=marginal" \
         "done_colab_conf_mondrian calibrate.grouping=mondrian_grade" \
         "done_colab_conf_alpha05 calibrate.alpha=0.05" \
         "done_colab_conf_alpha15 calibrate.alpha=0.15" \
         "done_colab_conf_alpha20 calibrate.alpha=0.20"; do
  set -- $v
  uv run python -m thesis_final evaluate --logits-dir "$base" profile=gpu profile.sync.enabled=true \
    run.name="$1" evaluate.n_boot=2000 "$2"
done
```

### Step 5. By hand, 2026-12-11 morning: the scratch run vs the benchmark (recipe effect)

```bash
PYTHONPATH=$CMP_SRC $PY -m thesis_final compare --base runs/261211011646_done_colab_abl_scratch_e200
PYTHONPATH=$CMP_SRC $PY -m thesis_final compare --base runs/261211024354_done_rtx_abl_scratch_e200
```

Output: `<scratch run>/compare/compare.{json,md}`. Now that PR #4 is merged, the same command on main is
`uv run python -m thesis_final compare --base <run> [--vs <run> ...]`.

### Step 6. By hand, 2026-12-11 evening: RTX conformal variants and the Colab figures

```bash
# 6.1 conformal variants on the RTX final logits (rtx_conf.sh, 22:18 to 22:23) -> runs/*_done_rtx_conf_*, synced
base=runs/261210212642_done_rtx_final
for v in "done_rtx_conf_marginal calibrate.grouping=marginal" \
         "done_rtx_conf_mondrian calibrate.grouping=mondrian_grade" \
         "done_rtx_conf_alpha05 calibrate.alpha=0.05" \
         "done_rtx_conf_alpha15 calibrate.alpha=0.15" \
         "done_rtx_conf_alpha20 calibrate.alpha=0.20"; do
  set -- $v
  uv run python -m thesis_final evaluate --logits-dir "$base" profile=gpu profile.sync.enabled=true \
    run.name="$1" evaluate.n_boot=2000 "$2"
done

# 6.2 figures of the Colab-trained runs (not drawn on the VM, section 3) and their upload -> colab_figures.log
for r in 261210215346_done_colab_final 261210224545_done_colab_abl_tau0 261210233405_done_colab_abl_augbase \
         261211002233_done_colab_abl_augnone 261211011646_done_colab_abl_scratch_e200; do
  .venv/bin/python -m thesis_final figures --run runs/$r
  rclone --config "$RCLONE_CONF" copy runs/$r/figures "$THESIS_FINAL_REMOTE/runs/$r/figures"
done
```

Each run got 9/9 figures (19 files with `keterangan.md`), the same set the RTX runs got on their own.

### Progress and checks

```bash
tail -f runs/_launch_logs/rtx.log            # likewise colab_vm1.log, colab_vm2.log, postrun.log
uv run python scripts/colab_ctl.py status     # Colab sessions and jobs
rclone --config "$RCLONE_CONF" lsf --dirs-only "$THESIS_FINAL_REMOTE/runs" | grep _done_   # what is on the remote
```

## 9. Appendix comparisons, group A: backbone and initialisation (pre-registered 2026-12-17)

Written and committed **before** any of these runs started. These runs answer "why this choice and not another"
for the appendix only. **They never reselect the model:** Bab IV keeps reporting the locked final model of
section 1, whatever these runs show. A result that favours an alternative is reported as it is in the appendix and
named in Bab V (limitations / future work).

### 9.1 Runs

Identical recipe to the final model (section 1); only `backbone=` changes. No per-backbone hyperparameter tuning
(stated as a limitation in the appendix). ViT-S keeps its catalogue schedule (layer-wise lr decay 0.75, linear
warm-up 0.1 of the epochs, `configs/backbone/vit_small.yaml`), standard practice for ViT fine-tuning. Same seeds
(42, 1337, 2026), `evaluate.n_boot=2000`. Names use the prefix `appx_`, not `done_`, so that the deployed
validation app (which copies every `_done_` run) does not pick them up.

| ID | Question | Override | Colab (L4), main | RTX 3060, replication |
|---|---|---|---|---|
| A1a | ResNet-34 vs ConvNeXt-T | `backbone=convnext_tiny` | `appx_colab_convnext` | `appx_rtx_convnext` |
| A1b | ResNet-34 vs ViT-S/16 | `backbone=vit_small` | `appx_colab_vit` | `appx_rtx_vit` |

No new runs for the rest of group A:

- A2, ImageNet pretraining vs scratch: the existing `done_*_abl_scratch_e200` (section 2, R3). Scratch with 50
  epochs is not rerun: 200 epochs is the stronger opponent.
- A3, self-supervised pretraining (MAE, DINO, ChronoCon): not run in this repo. The appendix cites the exploratory
  study (new-slr, RQ1) and the literature, and says that those numbers cannot be reproduced from this repo.

### 9.2 Analysis (fixed before the runs)

- `compare`, per hardware: final vs A1a and final vs A1b (Colab: base `261210215346_done_colab_final`; RTX: base
  `261210212642_done_rtx_final`). Paired patient-level bootstrap of the seed means, 2,000 resamples, seed 0; Holm
  per comparison over the 7 benchmark metrics (QWK, MAE, BACC, ACC, W1-ACC, P/N-SEN, P/N-ACC); `p_holm_all` is
  also reported. The Colab pair is the reported one; the RTX pair is the cross-hardware replication.
- Conformal results (marginal coverage, mean set size, coverage per DGCP group) per backbone: descriptive, from
  each run's `results.json` (stages 5-6 run automatically).
- Compute cost per backbone (`cost` command): parameters, GMACs per joint (1 x 224 x 224), fp32 inference time per
  joint on one GPU (batch 1 latency and batch 32 throughput, RTX 3060, all backbones measured in the same session),
  and training time per seed from each run's `train.json` (per hardware).

### 9.3 Execution

All runs on commit `44e1fe7` (branch `appendix-a-backbones`: this section + the `cost` command; the training code
is the same as `6a67e37`). Before the launch, both backbones passed `check --stage 3 profile=gpu backbone=<b>` and
a one-epoch end-to-end smoke run on 256 joints (scratchpad, not kept).

| Queue | Order | Status |
|---|---|---|
| RTX 3060 (`rtx_appx.sh`) | A1a, A1b | DONE 2026-12-17 01:55 to 06:02 (`261217015521_appx_rtx_convnext`, `261217041956_appx_rtx_vit`); the reported pair |
| Colab L4, session `appx` (`colab_appx.sh`) | A1a, A1b | NOT RUN, on hold. Try 1 (01:55) and try 2 (02:01; L4 refused twice with HTTP 503, granted at 02:19): the VM vanished 30-90 s after the first job started, before any log reached the remote; no compute units used |
| Colab diagnostic, session `diag` (`diag_appx.sh`) | idle VM, then a ConvNeXt smoke run | 02:23-02:30: the VM vanished **while idle** (a `sleep` loop, 1.8 of 54 GB RAM used), 70 s after setup; `colab sessions` then reports no session on the server. So the cause is on the Colab side, not the backbones. The 503 message suggests opening colab.research.google.com in a browser to accept the Terms of Service; the CLI (google-colab-cli 0.8.1) is unchanged since 2026-12-05 |

**Decision (user, 2026-12-17 ~03:20):** group A is reported with the RTX pair (`appx_rtx_*` vs
`261210212642_done_rtx_final`, same hardware; the appendix states the hardware, since Bab IV's main run is the L4
one). Colab try 3 (03:08, after the user had opened Colab in a browser: nothing to accept, notebooks work) failed in
the same way. A raw-CLI VM with no setup survived 10 min (`probe_cli.log`), so the trigger lies in the `colab_ctl.py`
setup path; it is debugged as a separate task (result: section 10). No Colab job has run since 2026-12-11.

Scripts and logs (gitignored): `runs/_launch_logs/scripts/{rtx_appx,colab_appx}.sh`,
`runs/_launch_logs/{rtx_appx,colab_appx,colab_appx_try1,colab_appx_try2,diag_appx,probe_cli}.log`. Each queue sends a Telegram/ntfy message when it ends.

```bash
set -a; source .env; set +a
# RTX
uv run python -m thesis_final run profile=gpu profile.sync.enabled=true run.name=appx_rtx_convnext evaluate.n_boot=2000 backbone=convnext_tiny
uv run python -m thesis_final run profile=gpu profile.sync.enabled=true run.name=appx_rtx_vit evaluate.n_boot=2000 backbone=vit_small
# Colab (same retry loop as section 8, step 2)
C="uv run python scripts/colab_ctl.py"
$C up -s appx --gpu L4
$C run -s appx --job appx_colab_convnext -- run profile=colab run.name=appx_colab_convnext evaluate.n_boot=2000 backbone=convnext_tiny
$C run -s appx --job appx_colab_vit      -- run profile=colab run.name=appx_colab_vit evaluate.n_boot=2000 backbone=vit_small
$C stop -s appx
```

Post-run, on the same commit (2026-12-17 ~09:00). `compare` writes into the base run's `compare/` folder: the
earlier `compare.md`/`compare.json` (11 Dec, final vs the benchmark only) were overwritten locally; the benchmark
rows are unchanged, and the 11 Dec files are kept on the remote as `compare/compare_20261211.{md,json}`. Both
folders were synced to the remote on 2026-12-17 22:51.

```bash
uv run python -m thesis_final compare --base 261210212642_done_rtx_final --vs 261217015521_appx_rtx_convnext 261217041956_appx_rtx_vit
uv run python -m thesis_final cost    --base 261210212642_done_rtx_final --vs 261217015521_appx_rtx_convnext 261217041956_appx_rtx_vit
```

### 9.4 Results (RTX 3060 pair; the reported one)

Test split: 4,272 joints, 101 patients; seed means of 3 seeds. Difference = final - other; for MAE a negative
difference favours the final model. Holm within each comparison (7 metrics). Source:
`runs/261210212642_done_rtx_final/{compare,cost}/`.

| Metric | ResNet-34 (final) | ConvNeXt-T | p_holm | ViT-S/16 | p_holm |
|---|---:|---:|---:|---:|---:|
| QWK | 0.535 | 0.542 | 0.650 | 0.501 | 0.111 |
| MAE | 0.382 | **0.361** | 0.040 | 0.419 | 0.004 (final better) |
| BACC | 0.459 | 0.438 | 0.384 | 0.425 | 0.172 |
| ACC | 0.698 | **0.715** | 0.018 | 0.672 | 0.004 (final better) |
| W1-ACC | 0.938 | 0.943 | 0.384 | 0.931 | 0.028 (final better) |
| P/N-SEN | **0.594** | 0.547 | 0.004 (final better) | 0.595 | 0.884 |
| P/N-ACC | 0.759 | 0.774 | 0.064 | 0.738 | 0.005 (final better) |

- **ConvNeXt-T:** QWK not different (p_holm 0.65). Better MAE (-0.022) and ACC (+0.017); worse P/N-SEN (-0.047,
  p_holm 0.004), the clinically weighted metric of the benchmark. No metric favours either backbone across the
  board, so the choice of ResNet-34 rests on P/N-SEN and cost (below). This differs from new-slr (ConvNeXt-T QWK
  +0.068, p_Holm 0.001); there the anchor was different (base aug, AMP, InvSqrtSampler), so the gap does not carry
  over to the final recipe.
- **ViT-S/16:** worse than ResNet-34 on MAE, ACC, W1-ACC and P/N-ACC (p_holm <= 0.028); no metric better.

Conformal (Mondrian APS range, DGCP groups {0}, {1}, {2,3,5}, alpha 0.1; descriptive, seed means):

| Backbone | Marginal coverage | Coverage grade 0 | grade 1 | grades >= 2 | Mean set size | Singleton share |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-34 (final) | 0.960 | 0.966 | 0.943 | 0.949 | 3.18 | 0.137 |
| ConvNeXt-T | 0.960 | 0.956 | 0.967 | 0.973 | 4.23 | 0.061 |
| ViT-S/16 | 0.954 | 0.949 | 0.963 | 0.967 | 4.03 | 0.077 |

All three meet the 0.90 target in every group. ResNet-34 gives the smallest sets (3.18 of 5 grades) and about twice the
singleton share, i.e. the most informative ranges at the same coverage.

Compute cost (fp32, RTX 3060, same session; training time per seed on the RTX 3060 with AMP):

| Backbone | Params (M) | GMACs/joint | Latency batch 1 (ms) | Batch 32 (ms/joint) | Train min/seed |
|---|---:|---:|---:|---:|---:|
| ResNet-34 (final) | 21.28 | 3.59 | 2.51 | 1.06 | 25.7 |
| ConvNeXt-T | 27.82 (1.31x) | 4.45 (1.24x) | 3.89 (1.55x) | 2.68 (2.53x) | 47.2 (1.84x) |
| ViT-S/16 | 21.47 (1.01x) | 4.20 (1.17x) | 3.61 (1.44x) | 2.33 (2.20x) | 33.4 (1.30x) |

Appendix wording: the comparison supports keeping ResNet-34, not a reselection; it is one hardware (RTX 3060),
no per-backbone tuning, and the Colab pair was not run (section 9.3).

## 10. Colab on hold: the VM is terminated after a Drive write (diagnosis 2026-12-17)

**Decision (user, 2026-12-17 ~23:55):** Colab stays on hold; the next appendix groups run on the RTX 3060 only. No
code change in `colab_ctl.py`. Colab compute units left: 231.85.

**Cause.** Since 2026-12-17 a Colab VM disappears (no longer listed by `colab sessions`, no session on the server)
within about 30 s after **rclone writes a file to Google Drive from the VM**. Reading Drive from the VM is fine. On
2026-12-11 the same writes worked, so the change is on the Colab side. `colab_ctl.py` writes to Drive at the end of
every job (the runner copies `job.log` and `job.rc`, section 3), so the VM vanished right after the `up` setup job,
before any training (section 9.3).

| Probe (all on L4, hard time limit, VM stopped on exit) | Result |
|---|---|
| `bisect_setup.sh`: every `up` step run by hand, no Drive write | survived all steps, 04:20-04:37 |
| `bisect_ctl.sh`: `colab_ctl up` only, no job | VM gone 30 s after the setup job ended (its runner wrote to Drive) |
| `probe_cli.sh`: raw CLI VM, no setup | survived 10 min |
| `probe_write.sh` (22:54-23:12): install rclone, then Drive read (`lsf`), then one 32-byte Drive write (`copyto`) | alive 2.5 min after install and 2.5 min after the read; **gone within 30 s after the write** (the file did arrive) |
| `probe_drivemount.sh`, 2 tries (23:33, 23:50): `colab drivemount` (official Drive mount) | `drive.mount` fails after ~7 s (`ValueError: mount failed`); the browser consent prompt appears only after the failure, on every new VM, so a headless VM cannot mount Drive. VM stopped by hand |

Alternatives not taken: another rclone remote for the VM (Cloudflare R2: rejected by the user, free tier with
limits); `colab drivemount` (needs a human click per VM, and a write through it is untested); no VM writes and
`colab download` after each seed (code change, and results of a seed in progress are lost if the VM dies).

Scripts and logs (gitignored): `runs/_launch_logs/scripts/{bisect_setup,bisect_ctl,probe_cli,probe_write,probe_drivemount}.sh`,
`runs/_launch_logs/{bisect_setup,bisect_ctl,probe_cli,probe_upload,probe_write,probe_drivemount,probe_drivemount2}.log`.
`probe_upload.log` (2026-12-17 morning) is inconclusive: rclone was not installed, so no write took place.

To use Colab again, first run `probe_write.sh` (about 0.2 units): resume only if the VM survives the Drive write.

## 11. Appendix comparisons, group B: conformal score, output form and calibration (pre-registered 2026-12-18)

Written and committed **before** the code and the runs. Same rule as section 9: appendix only, **never a
reselection** of the locked final model (section 1). No GPU: every arm reruns only stages 5-6 (`evaluate
--logits-dir`) on the logits of the two final runs, so nothing is retrained and Colab is not needed (section 10).

### 11.1 Arms

Each arm changes one setting of the final recipe; everything else (split of the validation patients, T grid,
alpha 0.10, DGCP groups {0}, {1}, {2,3,5}, `min_class_n` 100, `score_tol`, seeds 42/1337/2026) stays as in section 1.
New config keys, whose defaults reproduce the final model exactly: `calibrate.score` (`aps`), `calibrate.output`
(`range`), `calibrate.method` (`ts`), `calibrate.raps_lambda` (0.01), `calibrate.raps_kreg` (1).

| ID | Question | Override | Run name (Colab base / RTX base) |
|---|---|---|---|
| B1a | APS vs LAC | `calibrate.score=lac` (score 1 - p_y) | `appx_colab_cp_lac` / `appx_rtx_cp_lac` |
| B1b | APS vs RAPS | `calibrate.score=raps` (non-randomised; lambda 0.01, k_reg 1, fixed a priori: with 5 classes a tuned k_reg has no room) | `appx_colab_cp_raps` / `appx_rtx_cp_raps` |
| B2 | range [min, max] vs the raw set | `calibrate.output=set` | `appx_colab_cp_set` / `appx_rtx_cp_set` |
| B3a | TS vs no calibration | `calibrate.method=none` (T = 1) | `appx_colab_cal_none` / `appx_rtx_cal_none` |
| B3b | TS vs vector scaling | `calibrate.method=vector` (per-class scale and bias, 2k parameters, NLL on half A by L-BFGS from w = 1, b = 0) | `appx_colab_cal_vector` / `appx_rtx_cal_vector` |

For every score the top-1 class always enters the set (as in the final model); with `output=range` the set becomes
the range [min, max]. Not run: Dirichlet calibration (its ODIR hyperparameters would need tuning; not chosen),
randomised scores, other alphas and groupings (already in `done_*_conf_*`, section 2).

Bases: `261210215346_done_colab_final` (L4, the run of Bab IV: the reported numbers) and
`261210212642_done_rtx_final` (RTX 3060: the replication). `evaluate.n_boot=2000` as for every run.

### 11.2 Analysis (fixed before the runs)

- Conformal, every arm vs the final model, descriptive (seed means): marginal coverage, coverage per DGCP group
  (grade 0, grade 1, grades >= 2), mean set size, singleton share. For B2 also the share of raw APS sets that are
  not contiguous (the reason the final model reports a range).
- Calibration on the test split, B3 arms vs TS, descriptive: NLL, Brier, ECE, classwise ECE (15 bins).
- B3b changes the predicted grade (TS and T = 1 do not): `compare --base <final> --vs <cal_vector>` per hardware,
  paired patient-level bootstrap, 2,000 resamples, seed 0, Holm over the 7 benchmark metrics.
- Expected and stated in the appendix whatever the result: every arm keeps the 1 - alpha guarantee by construction
  (split conformal), so the arms differ in set size and in coverage per group, not in validity.

### 11.3 Execution

Code on commit `45e1649` (the options of 11.1; defaults checked first: re-evaluating both final runs with the new
code gives byte-identical `predictions.csv` and the same numbers in `results.json`/`calibration.json`, only the 5
new config keys are added). CPU only, 2026-12-18 00:09-00:20, all synced to the remote.
The first two `cal_vector` runs (00:13, 00:17) stopped at the summary line (it formatted a missing temperature);
fixed in `771bb6e`, the two incomplete folders (never synced) deleted, and both arms rerun at 00:18-00:20.

```bash
set -a; source .env; set +a
# runs/_launch_logs/scripts/appx_b.sh -> runs/_launch_logs/appx_b.log
for hw in colab rtx; do
  [ $hw = colab ] && base=runs/261210215346_done_colab_final || base=runs/261210212642_done_rtx_final
  for v in "cp_lac calibrate.score=lac" "cp_raps calibrate.score=raps" "cp_set calibrate.output=set" \
           "cal_none calibrate.method=none" "cal_vector calibrate.method=vector"; do
    set -- $v
    uv run python -m thesis_final evaluate --logits-dir "$base" profile=gpu profile.sync.enabled=true \
      run.name="appx_${hw}_$1" evaluate.n_boot=2000 "$2"
  done
done
# B3b compare, written into the vector run (the final runs' compare/ folders stay as they are)
uv run python -m thesis_final compare --base 261210215346_done_colab_final --vs 261218001835_appx_colab_cal_vector --no-benchmark --out runs/261218001835_appx_colab_cal_vector/compare
uv run python -m thesis_final compare --base 261210212642_done_rtx_final   --vs 261218001927_appx_rtx_cal_vector   --no-benchmark --out runs/261218001927_appx_rtx_cal_vector/compare
```

Run folders: `261218000955_appx_colab_cp_lac`, `261218001048_appx_colab_cp_raps`, `261218001140_appx_colab_cp_set`,
`261218001232_appx_colab_cal_none`, `261218001835_appx_colab_cal_vector`; `261218001346_appx_rtx_cp_lac`,
`261218001443_appx_rtx_cp_raps`, `261218001535_appx_rtx_cp_set`, `261218001630_appx_rtx_cal_none`,
`261218001927_appx_rtx_cal_vector`.

### 11.4 Results (Colab base = the reported numbers; RTX in brackets)

Test split, 4,272 joints, seed means of 3 seeds; alpha 0.10 (target coverage 0.90 in every group).

| Arm | Marginal coverage | Grade 0 | Grade 1 | Grades >= 2 | Mean set size | Singleton share |
|---|---:|---:|---:|---:|---:|---:|
| Final: APS, range, TS | 0.954 (0.960) | 0.963 (0.966) | 0.928 (0.943) | 0.937 (0.949) | 3.12 (3.18) | 0.157 (0.137) |
| B1a LAC | 0.908 (0.900) | 0.908 (0.902) | 0.907 (0.904) | 0.902 (0.885) | 2.82 (2.71) | 0.239 (0.239) |
| B1b RAPS | 0.947 (0.956) | 0.953 (0.956) | 0.927 (0.959) | 0.937 (0.952) | 3.02 (3.13) | 0.152 (0.104) |
| B2 raw set | 0.946 (0.947) | 0.963 (0.966) | 0.897 (0.883) | 0.912 (0.921) | 2.89 (2.93) | 0.157 (0.137) |
| B3a no calibration | 0.959 (0.964) | 0.971 (0.973) | 0.921 (0.934) | 0.937 (0.948) | 3.13 (3.20) | 0.186 (0.158) |
| B3b vector scaling | 0.988 (0.986) | 0.997 (0.998) | 0.982 (0.962) | 0.927 (0.942) | 3.15 (3.69) | 0.034 (0.068) |

Calibration on the test split (after the calibration step of each arm):

| Method | NLL | Brier | ECE | Classwise ECE | QWK |
|---|---:|---:|---:|---:|---:|
| TS (final) | 0.829 (0.809) | 0.430 (0.422) | 0.028 (0.023) | 0.070 (0.065) | 0.527 (0.535) |
| None (T = 1) | 0.905 (0.872) | 0.445 (0.435) | 0.094 (0.088) | 0.070 (0.065) | 0.527 (0.535) |
| Vector scaling | 0.719 (0.712) | 0.379 (0.377) | 0.076 (0.069) | 0.032 (0.030) | 0.263 (0.283) |

- **B1a LAC:** the most efficient sets (2.82 vs 3.12 grades, singleton share 0.24 vs 0.16) with coverage close to
  the 0.90 target (APS with the range over-covers at 0.95). The group >= 2 is at the target on Colab (0.902) and
  just below it on RTX (0.885; the per-group guarantee holds in expectation, not per test split). State plainly:
  on this data LAC gives smaller sets; APS was fixed a priori for its adaptive (instance-dependent) sets.
- **B1b RAPS:** almost the same as APS (lambda 0.01 is a small penalty with 5 classes); slightly smaller sets.
- **B2 raw set:** 18.0% (19.7%) of the APS sets have a gap (e.g. {0, 2}), which a clinician cannot read as a range
  of severity. Closing the gap adds 0.23 (0.25) grades on average and raises the coverage of grade 1 from 0.897
  to 0.928 (0.883 to 0.943), the group under the target with the raw set.
- **B3a no calibration:** the same predictions (TS keeps the argmax); TS lowers the top-label ECE from 0.094 to
  0.028 and the NLL from 0.905 to 0.829. Conformal coverage is valid either way (split conformal does not need
  calibrated probabilities); the sets are nearly the same.
- **B3b vector scaling:** lower NLL, Brier and classwise ECE, but its per-class bias learns the class prior of the
  imbalanced validation half back (bias of grade 0 about +2) and undoes the logit adjustment of training: 98% of
  the test joints are predicted grade 0 (true share 73%; TS 69%). Paired bootstrap vs the final model (Holm, 7
  metrics), Colab [RTX]: QWK 0.527 -> 0.263 [0.535 -> 0.283], BACC 0.446 -> 0.299 [0.459 -> 0.319], P/N-SEN
  0.615 -> 0.058 [0.594 -> 0.069], W1-ACC lower, all p_holm <= 0.004; ACC higher (+0.053 [+0.043], p_holm 0.004
  [0.006], the majority grade); MAE and P/N-ACC not different. This is the reason the final model uses a
  one-parameter, argmax-preserving calibration.

Appendix wording: the comparisons support the choices of the final model (TS, the range) or show a trade-off that
was fixed a priori (APS vs LAC); none of them reselects the model.

## 12. Appendix comparisons, groups C and D: ordinal head and class balancing (pre-registered 2026-12-18)

Written and committed **before** the code and the runs. Same rule as sections 9 and 11: appendix only, **never a
reselection** of the locked final model (section 1). RTX 3060 only (Colab on hold, section 10), so the base is
`261210212642_done_rtx_final` (same hardware, same commit family). Arms chosen by the user 2026-12-18; their
settings follow the exploratory study (new-slr, RQ2), where C1 and C2 had the highest validation scores of the
ordinal formulations, so that the appendix can cross-reference it.

### 12.1 Arms

Identical recipe to the final model (ResNet-34, ImageNet, strong augmentation, AdamW, cosine schedule, 50 epochs /
2000 steps, checkpoint on validation QWK, TS + DGCP conformal, seeds 42/1337/2026, `evaluate.n_boot=2000`); only
the settings below change. New config keys, whose defaults reproduce the final model exactly: `train.head`
(`softmax`), `train.corn_weight` (0.5), `train.class_weight` (`none`), `train.sampler` (`shuffle`).

| ID | Question | Override | Run name |
|---|---|---|---|
| C1 | softmax + LA vs an ordinal head | `train.head=corn` (CORN, Shi et al. 2023: K-1 conditional logits; logit adjustment with the conditional prior log-odds, tau 1) | `appx_rtx_corn_la` |
| C2 | softmax + LA vs softmax + LA + an ordinal regulariser | `train.head=softmax_corn` (the final softmax head + LA, plus an auxiliary CORN head with conditional LA, loss CE + 0.5 * CORN; predictions from the softmax head) | `appx_rtx_cornreg` |
| D1 | LA vs class weights | `train.logit_adjust_tau=0 train.class_weight=inv_freq` (CE weights n / (K n_c), normalised to mean 1) | `appx_rtx_cweight` |
| D2 | LA vs oversampling | `train.logit_adjust_tau=0 train.sampler=balanced` (sampling with replacement, weight 1 / n_c, N draws per epoch, generator seeded once per seed) | `appx_rtx_oversample` |

CORN output: the K-1 conditional probabilities give P(Y > k) by a cumulative product and the class probabilities
p_c = P(Y > c-1) - P(Y > c) (clipped at 1e-7 and renormalised). Stage 4 stores **log p_c** as the 5 class logits, so
stages 5-6 are unchanged: softmax(log p / T) is temperature scaling of p, the predicted grade is the argmax of p
(the same decoding as every other arm; the original CORN rank decoding is not used), and checkpoint selection uses
the same argmax. C2 stores the logits of its softmax head. Differences to new-slr, stated in the appendix: its anchor
used base augmentation and an inverse-square-root sampler, and its class weights were inverse-square-root.

Not run: other ordinal losses (CORAL, cumulative link, SORD, focal ordinal) and other balancing methods (focal, CB
loss, LDAM-DRW): weaker in new-slr and out of the time budget.

### 12.2 Analysis (fixed before the runs)

- `compare`, RTX base `261210212642_done_rtx_final`: group C = final vs C1 and C2 (output in the C1 run's
  `compare/`), group D = final vs D1 and D2 (output in the D1 run's `compare/`); `--no-benchmark`. Paired
  patient-level bootstrap of the seed means, 2,000 resamples, seed 0, Holm per comparison over the 7 benchmark
  metrics (QWK, MAE, BACC, ACC, W1-ACC, P/N-SEN, P/N-ACC); `p_holm_all` also reported.
- Descriptive, from each run's `results.json`: conformal coverage per DGCP group, mean set size, singleton share,
  ECE after TS; and for D, the existing `261210224606_done_rtx_abl_tau0` (plain CE, no balancing) as the reference
  of "no mitigation".
- Bab IV is unchanged whatever the result; an arm that beats the final model is reported as such in the appendix and
  named in Bab V.

### 12.3 Execution

Code on commit `488021d` (the options of 12.1; 16 new tests, including end-to-end training of each arm on synthetic
data; the rest of the suite unchanged with the defaults; a 1-epoch GPU smoke run with `data.limit=256` passed for
all four arms). RTX 3060, 2026-12-18
00:47-06:06, one queue, about 80 min per arm, all exit 0, each seed synced to the remote.

```bash
set -a; source .env; set +a
# runs/_launch_logs/scripts/rtx_appx_cd.sh -> runs/_launch_logs/rtx_appx_cd.log
common="profile=gpu profile.sync.enabled=true evaluate.n_boot=2000"
uv run python -m thesis_final run $common run.name=appx_rtx_corn_la    train.head=corn
uv run python -m thesis_final run $common run.name=appx_rtx_cornreg    train.head=softmax_corn
uv run python -m thesis_final run $common run.name=appx_rtx_cweight    train.logit_adjust_tau=0 train.class_weight=inv_freq
uv run python -m thesis_final run $common run.name=appx_rtx_oversample train.logit_adjust_tau=0 train.sampler=balanced
# compare (12.2), written into the C1 and D1 runs (the final run's compare/ folder stays as it is)
uv run python -m thesis_final compare --base 261210212642_done_rtx_final --vs 261218004758_appx_rtx_corn_la 261218020803_appx_rtx_cornreg --no-benchmark --out runs/261218004758_appx_rtx_corn_la/compare
uv run python -m thesis_final compare --base 261210212642_done_rtx_final --vs 261218032818_appx_rtx_cweight 261218044716_appx_rtx_oversample --no-benchmark --out runs/261218032818_appx_rtx_cweight/compare
```

Run folders: `261218004758_appx_rtx_corn_la`, `261218020803_appx_rtx_cornreg`, `261218032818_appx_rtx_cweight`,
`261218044716_appx_rtx_oversample`.

### 12.4 Results

Test split, 4,272 joints, 101 patients, seed means of 3 seeds, RTX 3060. Paired patient-level bootstrap vs the
final model (base - other; Holm over the 7 metrics within each comparison; `p_holm` in brackets).

| Metric | Final | C1 CORN + LA | C2 + CORN aux | D1 class weight | D2 oversampling |
|---|---:|---:|---:|---:|---:|
| QWK | 0.535 | 0.470 (0.004, final better) | 0.510 (0.50) | 0.497 (0.028, final better) | 0.505 (0.30) |
| MAE | 0.382 | 0.405 (0.10) | 0.397 (0.11) | 0.406 (0.004, final better) | 0.399 (0.19) |
| BACC | 0.459 | 0.403 (0.015, final better) | 0.451 (1.00) | 0.412 (0.036, final better) | 0.405 (0.004, final better) |
| ACC | 0.698 | 0.681 (0.10) | 0.689 (0.07) | 0.670 (0.004, final better) | 0.678 (0.004, final better) |
| W1-ACC | 0.938 | 0.932 (0.23) | 0.937 (1.00) | 0.941 (0.17) | 0.939 (0.94) |
| P/N-SEN | 0.594 | 0.532 (0.07) | 0.593 (1.00) | 0.623 (0.08) | 0.570 (0.77) |
| P/N-ACC | 0.759 | 0.733 (0.006, final better) | 0.752 (0.18) | 0.731 (0.004, final better) | 0.737 (0.004, final better) |

Descriptive (from each run's `results.json`; alpha 0.10; the plain-CE ablation `261210224606_done_rtx_abl_tau0` as
the "no mitigation" reference for D):

| Arm | Recall grade >= 2 | Predicted grade 0 | ECE before / after TS | T | Coverage | Grade 0 | Grade 1 | Grades >= 2 | Mean set size | Singleton share |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Final (softmax + LA) | 0.375 | 0.708 | 0.088 / 0.023 | 1.53 | 0.960 | 0.966 | 0.943 | 0.949 | 3.18 | 0.137 |
| C1 CORN + LA | 0.305 | 0.716 | 0.035 / 0.032 | 1.20 | 0.934 | 0.922 | 0.993 | 0.924 | 3.41 | 0.017 |
| C2 softmax + LA + CORN aux | 0.348 | 0.702 | 0.108 / 0.021 | 1.63 | 0.955 | 0.951 | 0.972 | 0.960 | 3.84 | 0.059 |
| D1 class weight | 0.317 | 0.665 | 0.092 / 0.042 | 1.63 | 0.934 | 0.921 | 0.988 | 0.941 | 3.73 | 0.037 |
| D2 oversampling | 0.302 | 0.699 | 0.091 / 0.041 | 1.80 | 0.926 | 0.916 | 0.965 | 0.934 | 3.70 | 0.083 |
| Reference: plain CE (tau 0) | 0.251 | 0.859 | 0.105 / 0.023 | 1.67 | 0.980 | 0.993 | 0.947 | 0.943 | 3.29 | 0.152 |

True share of grade 0 in the test split: 0.730.

- **No arm is better than the final model on any metric after Holm.** Every significant difference favours the
  final model. The numerical leads of an arm are small and not significant: D1 on P/N-SEN (+0.029, raw p 0.042,
  p_holm 0.084) and D1/D2 on W1-ACC (+0.003 / +0.000).
- **C1 CORN + LA:** worse QWK (-0.065), BACC and P/N-ACC. Its raw probabilities are better calibrated (ECE 0.035
  before TS, T 1.20) but flat: the range is a single grade for only 1.7% of the joints (final 13.7%), with mean
  size 3.41 grades. It rarely predicts grade 3 (0.4% of the joints vs 1.7% for the final model).
- **C2 auxiliary CORN:** no significant difference on any metric (QWK -0.025, p_holm 0.50); larger conformal ranges
  (3.84 vs 3.18 grades). The ordinal regulariser adds no measurable benefit to softmax + LA.
- **D1 class weights / D2 oversampling:** both correct the bias of plain CE (predicted grade 0: 0.86 for plain CE,
  0.67 / 0.70 with D1 / D2, true 0.73), and both are worse than logit adjustment: D1 on QWK, MAE, BACC, ACC and
  P/N-ACC, D2 on BACC, ACC and P/N-ACC. Both lower the recall of grades >= 2 (0.317 / 0.302 vs 0.375), have higher
  ECE after TS (0.042 / 0.041 vs 0.023), and give larger conformal ranges (3.73 / 3.70 grades).
- Conformal coverage stays at or above the 0.90 target in every DGCP group for all arms (lowest: D2 grade 0, 0.916).

Appendix wording: the ordinal heads and the classic rebalancing methods are no better than softmax + logit
adjustment on this data; the comparisons support the final recipe and do not reselect it. When citing the
exploratory study (new-slr, RQ2), state the differences of setup listed in 12.1.

## 13. Expert validation: the data is closed, single-reader analysis (decided 2026-12-29, after the data was seen)

### 13.1 What was collected

- Export: dashboard, 2026-12-28 16:25 UTC, `runs/validasi_ekspor_20261228_2325/` (unpacked; not in git, like all of
  `runs/`). App commit `25aa0cd`, model `261210212642_done_rtx_final` seed 42 (weights `c14d1364…`), priority list
  `cf375f4d…`, protocol 0.1. `phase1.csv` sha256 `3c30d6a5…`; every file matches its hash in `manifest.json`.
- One expert, A01: radiologist, >= 10 years, familiarity with SvdH 1 of 5 ("never used it"), consent v1.
- The two Priority-1 hands (patient HMCRD_P0141, left and right) finished: 32 joints, none marked not
  gradable, no free note. No Priority-2 hand and no other hand. The practice hand and the superadmin hand are left
  out by the export, as designed.
- **The data collection is closed with this export** (user, 2026-12-29): the expert has no time for more hands, and
  no second expert can be found within the thesis time.

### 13.2 Deviation from the protocol

The protocol needs at least two experts on Priority 1 (and Priority 2 for the per-patient bootstrap). With one
expert, the primary analysis (Krippendorff's alpha, inter-expert QWK, D against the 0.10 margin), the per-patient
sensitivity analysis and the exploratory analysis cannot be computed; the report says so. The thesis states this as
a deviation, and states that the analysis below was chosen after the data was seen.

### 13.3 Analysis (descriptive, added after the data)

- **Single reader against the label** (`analysis.single_reader`, report section "Analisis satu pembaca"): the
  dataset label takes the place of the second reader. It is a consensus of at least two independent readers,
  verified by a board-certified radiologist (RAM-H1200, Sec. 2). D = QWK(model, expert) - QWK(label, expert) on the
  Priority-1 joints, merged scale (grades 3-5 as one) with five grades as sensitivity. Percentile bootstrap over
  joints, 2,000 draws, seed 20261212. No margin and no equivalence claim. Reference, not a target: the independent
  radiologist of the benchmark reaches QWK 0.7334 against the consensus (five grades, 4,272 test joints; App. C.8,
  Table 10).
- **Secondary analyses 1-6** as in the protocol; with one expert, the "consensus" is that expert's blind score.
- **Per-joint table** `per_sendi.csv`: blind score, confidence, label, model grade and range, flag, phase-2 decision
  and final score, range judgement, CAM rating, active time per phase (idle threshold 120 s).

```bash
uv run --extra app python scripts/analyze_validation.py runs/validasi_ekspor_20261228_2325
# -> runs/validasi_ekspor_20261228_2325_analisis/{laporan.md,hasil.json,konsensus.csv,per_ahli.csv,per_sendi.csv}
```

### 13.4 Results (A01, 32 Priority-1 joints, 1 patient)

| Pair | QWK merged [95% CI] | QWK five grades [95% CI] | MAE (grade) | Exact |
|---|---|---|---:|---:|
| Model - label | 0.696 [0.380, 0.869] | 0.815 [0.577, 0.913] | 0.656 | 53.1% |
| Label - expert | 0.289 [0.114, 0.480] | 0.414 [0.164, 0.639] | 1.562 | 15.6% |
| Model - expert | 0.176 [0.030, 0.356] | 0.332 [0.098, 0.549] | 1.781 | 18.8% |
| D = model-expert - label-expert | -0.114 [-0.279, 0.049] | -0.082 [-0.237, 0.074] | | |

- **Score level:** mean grade expert 2.50, label 1.12, model 1.09. The expert is higher than the label on 24 joints,
  lower on 3, equal on 5, and gave grade 4 on 7 joints, a grade absent from the labels and the model's classes.
  Grades >= 2: expert 24, label 11, model 6. Per hand the pattern is the same (left: D -0.084; right: -0.138).
- **Conformal ranges:** contain the expert's score on 84.4% of the joints (merged; 68.8% five grades), the label on
  100%. The expert judged the range not plausible on 6 joints, all scored 3-4 by the expert, above the range.
- **Triage:** 4 blue joints (12.5%; 13.5% of phase-1 active time). On one (MCP-T, left) the expert gave 3 where
  model and label gave 0.
- **Revisions:** 26 joints differ from the model, 5 revised (19.2%), all toward the model.
- **CAM:** median 4 of 5 (22 of 26 rated 4; one rated 1, CMC-T left).
- **Time (120 s threshold):** per hand 5.1 min in phase 1 and 4.6 min in phase 2; per joint 9 s and 15 s (medians).

### 13.5 Thesis wording

- Frame: a feasibility study of the two-phase workflow plus a case study with one independent reader.
- Allowed: the workflow works and its time is measured; in this case the model is not measurably further from the
  expert than the dataset label is (CI of D contains 0); the expert rated the CAM as helpful (median 4); the
  conformal ranges held 84% of the expert's scores.
- Not allowed: the model is equivalent to experts (the lower CI end of D, -0.279, is below -0.10, and one reader is
  not inter-expert variation); triage saves time in general; any result generalises to other readers or patients.
- Limitations: one reader, one patient (joints not independent, so the CIs are too narrow), analysis chosen after
  the data, a reader new to SvdH. The upward shift of the expert's scores is a finding about reader variability
  (initial inter-annotator ICC of the benchmark: 0.568), not a failure of the study.
- Privacy: with one expert the pseudonym protects only if A01 cannot be inferred. Keep the expert's name, position
  and institution away from the validation results (an acknowledgement, if any, only with the expert's consent),
  and keep exact dates of the expert's sessions out of the public repository and the thesis.
