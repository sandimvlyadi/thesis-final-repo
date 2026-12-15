# thesis-final

Reproducible code for the final model of a master's thesis: **ordinal classification of the
Sharp/van der Heijde (SvdH) bone-erosion score per joint on hand radiographs** of the
[RAM-H1200](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1) dataset.

**ResNet-34 (ImageNet) + strong augmentation + logit adjustment (τ = 1.0) → temperature scaling →
grouped Mondrian conformal prediction (α = 0.10, severity groups {0}, {1}, {2, 3, 5})**, trained with 3 seeds
(42, 1337, 2026).

Every component is configurable (backbone, augmentation, calibration, optional confidence-based sample
weighting), and the default configuration is the final model exactly.

## Pipeline

| # | Stage | Default | Outputs per seed (`runs/<yymmddHHMMSS>_<name>/s<seed>/`) |
|---|---|---|---|
| 1 | Preprocessing + augmentation | always | (in memory) |
| 2 | *Confidence-split* sample weights (out-of-fold) | off | `confidence_split/conf_split.csv` (run root) |
| 3 | Training | always | `model_best.pt`, `history.csv`, `train.json` |
| 4 | Inference (raw logits) | always | `val_logits.npz`, `test_logits.npz`, `infer.json` |
| 5 | Temperature scaling + grouped Mondrian conformal prediction (validation only) | always | `calibration.json` |
| 6 | Outputs + evaluation (test) | always | `predictions.csv`; run root: `results.json`, `report.md` |

Each run folder also stores the resolved `config.yaml` and `env.json` (exact software and hardware). A run
folder is never overwritten; `run.resume=<folder>` continues an interrupted run if the recipe is unchanged.

## Results

Default configuration, RAM-H1200 BE test split (4,272 joints), mean of 3 seeds, trained on Google Colab
(NVIDIA L4). Run `runs/261210215346_done_colab_final`, the main run of the final rerun; its ablations,
comparisons and conformal variants, and every command run, are in [RUNBOOK.md](RUNBOOK.md).

| Metric | Value |
|---|---:|
| Balanced accuracy, 4 levels (grades 3 and 5 merged) | 0.5190 |
| Balanced accuracy, 5 grades | 0.4461 |
| Quadratic weighted kappa | 0.5267 |
| Macro-F1 | 0.4365 |
| Recall of grade ≥ 2 | 0.3829 |
| Temperature T (per seed) | 1.2 / 1.9 / 1.7 |
| ECE, before → after temperature scaling | 0.0937 → 0.0275 |
| NLL, before → after temperature scaling | 0.9049 → 0.8290 |
| Conformal: marginal coverage / coverage of grade ≥ 2 | 95.43% / 93.67% |
| Conformal: mean prediction-range size (of 5) / singleton share | 3.12 / 15.68% |

### Conformal prediction

Each joint gets a range of grades that contains the true grade with probability ≥ 90%. Thresholds come from the
calibration half of the validation split only, with patient-level halves. The score is APS (Romano et al., 2020),
turned into a contiguous range because the grades are ordinal (Lu et al., 2022).

The default `calibrate.grouping=dgcp` follows Dynamically Grouped Conformal Prediction (Papaioannou et al., TMLR
2026, Algorithm 1):

- A grade with at least `calibrate.min_class_n` (100) calibration joints keeps its own threshold.
- A rarer grade uses the pooled threshold of its severity group in `calibrate.groups`.
- The groups follow the SvdH erosion definition: 0 = no erosion, 1 = discrete erosion, and 2 to 5 graded by
  the joint surface area affected, up to complete collapse (van der Heijde, J Rheumatol 1999, as summarised by
  Boini & Guillemin, Ann Rheum Dis 2001).
- A group with fewer than 1/α − 1 = 9 joints has no finite threshold (Ding et al., NeurIPS 2023). Its grades
  are then always in the range.

**Why the grades are grouped.** One threshold per grade (`calibrate.grouping=mondrian_grade`) puts grade 5
(20 calibration joints) at a threshold of 1 in every seed, so 91% of the test ranges cover all five grades. That
result was seen first. The grouping and `min_class_n` were then chosen post hoc, with reasons that use
validation data only:

- the grade-5 threshold of 1 is visible in `calibration.json`;
- a per-grade coverage with 20 joints has a standard deviation of 0.063;
- repeated patient-level splits of the validation set give the same ranges for every `min_class_n` ≥ 30.

The coverage guarantee holds per group, not per grade. On the test split, grade 5 alone is covered at 82–84% (mean of 3 seeds).

With the default grouping no threshold equals 1, so the result does not depend on `calibrate.score_tol`
(see [Reproducibility](#reproducibility)).

Re-running the default training on the same GPU type reproduces these numbers bit for bit. On another GPU the
numbers differ slightly: the same recipe on an RTX 3060 (`runs/261210212642_done_rtx_final`) gives BACC4 0.5229,
QWK 0.5350, and 96.00% / 94.89% conformal coverage (marginal / grade ≥ 2).

## Workflow from start to finish

Steps 1–3 are the same everywhere. Then train either on your own machine (A) or on Google Colab (B). Each
command is explained in more detail in the sections below.

**1. Install** ([Installation](#installation))

```bash
git clone https://github.com/sandimvlyadi/thesis-final-repo.git && cd thesis-final-repo
uv sync
uv run pytest -q                        # synthetic data; checks the installation
```

**2. Get the data** ([Data](#data)): accept the dataset conditions on Hugging Face, then

```bash
git lfs install
git clone https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1 data/RAM-H1200-v1
# data elsewhere? set RAM_H1200_ROOT=/path/to/SvdH_Scoring/SvdH_BE_Scoring (see .env.example)
```

**3. Check the data and the machine**

```bash
uv run python scripts/check_data.py profile=gpu                   # counts, classes, patient leakage
uv run python -m thesis_final check --stage 3 profile=gpu         # data, device, backbone contract
```

Use `profile=local` on a machine without a CUDA GPU.

**A. Train and evaluate on your own machine**

```bash
uv run python -m thesis_final run profile=gpu run.name=final      # stages 2-6, 3 seeds
uv run python -m thesis_final run profile=gpu run.resume=<folder> # only if it was interrupted
```

Results are written to `runs/<yymmddHHMMSS>_final/`: `report.md` (readable summary), `results.json` (all
metrics), and per seed the checkpoint, logits, calibration and `predictions.csv`. No data bundle is needed for
this path.

**B. Train and evaluate on Google Colab** ([Google Colab](#google-colab)). Requires the `colab` CLI (logged in)
and an rclone remote, here `gdrive:`, that the VM can also use.

```bash
# B1. Settings: put them in .env (see .env.example), then load them into the shell
#     RCLONE_CONF=/path/to/rclone.conf
#     THESIS_FINAL_REMOTE=gdrive:thesis-final-repo
set -a && source .env && set +a

# B2. Once per remote: build the BE data bundle and upload it (skip if it is already there)
uv run python scripts/make_data_bundle.py --src data/RAM-H1200-v1 --out dist
rclone --config "$RCLONE_CONF" copy dist "$THESIS_FINAL_REMOTE/data/"
#     The printed SHA-256 must equal profile.setup.data_bundle_sha256 in configs/profile/colab.yaml;
#     if your copy of the dataset differs, update that value.

# B3. Start a GPU VM, run the pipeline, release the VM
uv run python scripts/colab_ctl.py up -s thesis --gpu L4
uv run python scripts/colab_ctl.py run -s thesis --job final --stop-after -- run profile=colab run.name=final
uv run python scripts/colab_ctl.py status -s thesis          # check that the VM was released

# B4. Fetch the results
rclone --config "$RCLONE_CONF" copy "$THESIS_FINAL_REMOTE/runs/<folder>" runs/<folder>
```

The bundle only has to be built on a machine that has the dataset, and only once for each remote. A machine
that drives Colab with an existing bundle does not need the dataset itself.

**4. Predict on new joint images (optional)** ([Prediction](#prediction-on-new-images))

```bash
uv run python -m thesis_final predict --model-run runs/<folder> --images <folder with joint ROIs>
```

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13 (uv installs it if needed).

```bash
git clone https://github.com/sandimvlyadi/thesis-final-repo.git && cd thesis-final-repo
uv sync                       # exact versions from uv.lock; torch CPU on macOS, CUDA 13.0 on Linux
uv run pytest -q              # runs on a synthetic dataset; no download needed
```

Supported platforms (see `[tool.uv] environments` in `pyproject.toml`): macOS on Apple silicon and Linux x86_64.

## Data

The dataset is **not** included. RAM-H1200 is distributed by its authors on Hugging Face under
CC BY-NC-SA 4.0 (non-commercial, share-alike). Access is gated: accept the conditions on the
[dataset page](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1) first, then authenticate git with
a Hugging Face access token. Only the bone-erosion (BE) scoring subset is used.

```bash
git lfs install
git clone https://huggingface.co/datasets/TokyoTechMagicYang/RAM-H1200-v1 data/RAM-H1200-v1   # user name + token
uv run python scripts/check_data.py           # joint, patient and class counts; patient leakage
uv run python -m thesis_final check --stage 3 # data, splits, device, backbone contract
```

The default data location is `data/RAM-H1200-v1/SvdH_Scoring/SvdH_BE_Scoring`; set `RAM_H1200_ROOT` (or
`profile.data_root=...`) to use another one. Expected counts (joints with both an image and a score):
train 12,688 (154 patients), validation 2,240, test 4,272.

## Usage

```bash
# Full pipeline, stages 2-6, in one run folder (default = final model, 3 seeds)
uv run python -m thesis_final run profile=gpu
uv run python -m thesis_final run profile=gpu run.resume=<folder>                # continue; finished parts are skipped
uv run python -m thesis_final run profile=gpu backbone=vit_small run.name=vit    # another backbone from the catalogue
uv run python -m thesis_final run profile=gpu confidence_split.mode=compute run.name=cs   # + stage 2 (5-fold OOF)

# Smoke test on CPU (about 30 s)
uv run python -m thesis_final run data.limit=64 train.epochs=1 train.min_steps=0 'run.seeds=[42]' \
  train.workers=0 profile.workers=0 run.name=smoke
```

Stages can also be run separately:

```bash
uv run python -m thesis_final confidence-split profile=gpu run.name=cs-oof          # stage 2 only
uv run python -m thesis_final train profile=gpu [--infer|--evaluate]               # stage 3 (+4 / +4-6)
uv run python -m thesis_final infer --checkpoint-dir runs/<folder> [--evaluate]    # stage 4 (+5-6)
uv run python -m thesis_final evaluate --logits-dir runs/<folder>                  # stages 5-6
uv run python -m thesis_final config [key=value ...]                               # resolved configuration
uv run python -m thesis_final env                                                  # library versions (env.json)
```

`--checkpoint-dir` and `--logits-dir` expect a run folder with `s<seed>/model_best.pt` or
`s<seed>/{val,test}_logits.npz`.

### Thesis figures

After stages 5-6 every run folder gets `figures/`: vector PDFs (Times New Roman embedded) and PNG previews,
drawn at their final print width (`figures.width_cm`, default 14 cm = A4 text width with 4-3-3-3 cm margins),
with Indonesian labels and number format (0,449; 4.272), plus `keterangan.md` with a draft caption and data notes
per figure. The benchmark ResNet and MedMamba appear as cited reference values (RAM-H1200 Table 4, Figure 5,
Tables 23 and 33).

| File | Content | Needs |
|---|---|---|
| `kurva_pelatihan` | training loss, val QWK and val BACC per epoch, best epoch marked | `history.csv`, `train.json` |
| `matriks_konfusi` | row-normalised confusion matrix: ResNet, MedMamba, proposed model (seeds pooled) | |
| `matriks_konfusi_per_seed` | counts per seed | |
| `recall_presisi_per_grade` | recall and precision per grade vs the benchmark, with 95% CI (bootstrap) or seed range | |
| `diagram_reliabilitas` | reliability diagram before and after temperature scaling, ECE | `test_logits.npz` |
| `prediksi_konformal` | conformal range size, coverage per grade, per DGCP group and overall | |
| `forest_vs_benchmark` | the seven benchmark metrics, seed mean with 95% CI vs ResNet and MedMamba | `evaluate.n_boot > 0` |
| `qwk_per_sendi` | QWK per joint vs the benchmark | |
| `total_be_per_tangan` | total BE score per hand, predicted vs true, MAE and Pearson r | |

A figure whose input is missing is skipped with a reason in `keterangan.md`; a figure that fails never fails the
run. History and logits are also looked up in the folder the logits came from (`evaluate --logits-dir`).

```bash
uv run python -m thesis_final figures --run <run folder>              # (re)draw the figures of an existing run
uv run python -m thesis_final run profile=gpu figures.enabled=false    # no figures
```

### Comparing runs (ablations, benchmark)

`compare` tests whether a base run differs from other runs and from the published benchmark, on the test split:

- **Paired runs.** The test patients are resampled with replacement (patient-level bootstrap, default 2,000
  resamples, seed 0). Every run and every seed uses the same draw. Each run's metric is averaged over its seeds,
  and the difference `base - other` gives a 95% percentile CI and a two-sided p-value,
  `2 * min(P(d <= 0), P(d >= 0))`, floored at `1 / (n_boot + 1)`.
- **Benchmark.** The base run is compared with ResNet and MedMamba from RAM-H1200 Table 4. These are fixed
  numbers (one run each, no predictions), so the p-value covers only the base run's uncertainty.
- **Holm correction.** One family per comparison, over the seven benchmark metrics (QWK, MAE, BACC, ACC, W1-ACC,
  P/N-SEN, P/N-ACC), gives `p_holm`; this is the reported significance. `p_holm_all` pools all paired comparisons
  as a stricter check.

```bash
uv run python -m thesis_final compare --base <final run> --vs <ablation run> [<ablation run> ...]
uv run python -m thesis_final compare --base <final run> --no-benchmark --vs <run> --n-boot 5000
```

Runs are given as paths or as folder names under `runs/`. All runs must be evaluated on the same test joints.
The output is `<base>/compare/compare.json` and `compare.md` (or `--out <folder>`).

### Prediction on new images

```bash
# Joint ROIs: <folder>/<case>/<joint>.bmp|png (RAM-H1200 layout; joints R, U, IP, MCP-T, ... as in data.joints)
uv run python -m thesis_final predict --model-run <run folder> --images <folder>
```

The model, preprocessing, temperature and conformal thresholds are taken from the model run folder (which must
have completed stage 5). Results are written to `runs/<stamp>_predict/`:

- `s<seed>/predictions.csv` per seed: grade, probabilities and conformal range. The coverage guarantee holds per seed.
- `predictions_ensemble.csv`: mean over seeds with the union of the ranges (no coverage guarantee of its own).
- `predict.json`: model source, T, thresholds, and missing joints.

The repository does not detect or crop joints from full radiographs; it expects joint ROIs as in RAM-H1200.

### Model weights

Trained checkpoints are not stored in this repository. Because they are derived from RAM-H1200, any
redistribution of weights must respect the dataset license.

### Simulation and expert validation app

`app/` is a Streamlit app (user interface in Indonesian) with three pages: a simulation that follows one joint of the
dataset through a finished run, step by step, from the radiograph to the conformal range, with the real numbers at
every stage; a prediction page that grades every joint of an uploaded (or picked) dataset hand radiograph (joint boxes
from the annotation, no detector) and shows the hand score; and an expert validation page, where experts score joints blind and then review them against the
model, with locked answers and active-time measurement. Accounts are made by a superadmin; roles are superadmin,
expert and demo. The superadmin exports the answers by pseudonym, and `scripts/analyze_validation.py` turns an
export into the protocol's analysis; `scripts/simulate_validation.py` makes simulated data to try it on. See
[app/README.md](app/README.md).

```bash
uv run --extra app --env-file .env streamlit run app/server.py
```

## Configuration

| File | Content |
|---|---|
| `configs/final.yaml` | recipe of the final model and settings of stages 2, 4, 5 and 6 |
| `configs/backbone/*.yaml` | backbone catalogue: `resnet34` (default), `convnext_tiny`, `vit_small` |
| `configs/augment/*.yaml` | augmentation presets `strong` (default), `base` (stage-2 OOF models), `none`; every argument explicit |
| `configs/profile/*.yaml` | machines: `local` (CPU), `gpu` (CUDA workstation), `colab`; `auto` picks one |

Overrides: `group=name` selects a file (`backbone=vit_small`, `augment=base`, `profile=colab`) and `a.b=value`
overrides one key. Unknown keys and invalid combinations are rejected before a run starts. A profile can only
write `profile.*`, so it cannot change the recipe. Words such as `off/on/yes/no` must be quoted in YAML.

Environment variables (see `.env.example`; load them with `uv run --env-file .env ...` or export them):

| Variable | Used for | Default |
|---|---|---|
| `RAM_H1200_ROOT` | data root of the `local` and `gpu` profiles | `data/RAM-H1200-v1/SvdH_Scoring/SvdH_BE_Scoring` |
| `THESIS_FINAL_REMOTE` | rclone remote folder for run sync, Colab jobs and the data bundle | `gdrive:thesis-final-repo` |
| `RCLONE_CONF` | rclone config file (`local`/`gpu` sync, `colab_ctl.py`) | rclone's default |
| `THESIS_FINAL_TZ` | time zone of run-folder timestamps | `Asia/Jakarta` |
| `HF_TOKEN` | Hugging Face token, read by `huggingface_hub` when timm downloads ImageNet weights (optional) | anonymous |

Syncing run folders with rclone is off by default for `local` and `gpu` (`profile.sync.enabled=true` turns it
on) and required for `colab`, where the disk is lost when the session ends.

## Reproducibility

- **Pinned environment.** `uv.lock` fixes every package version; `env.json` records the actual environment
  of each run. albumentations is pinned to 2.0.8, whose defaults (e.g. `border_mode`) the presets rely on.
  `ShiftScaleRotate` is kept on purpose (its deprecation warning is silenced in the tests), because
  replacing it with `Affine` would change the augmentation stream.
- **Platform-independent resize.** OpenCV's bilinear resize of uint8 images rounds differently on ARM
  (e.g. Apple silicon) than on x86, and the model is sensitive to it. The default
  `preprocess.resize_impl=x86` is a NumPy replica of the x86 path that gives the same pixels on every machine
  and is bit-identical to OpenCV on x86 for input sizes that are a multiple of 8 (224 for every catalogue
  backbone; checked on the full validation split). For other sizes OpenCV's own result for the last few columns
  depends on the CPU.
- **Exact conformal boundary.** The APS score of the last-ranked class is 1, and a threshold can be 1 as well
  (e.g. with `calibrate.grouping=mondrian_grade`); whether `1.0000000000000002 <= 0.9999999999999999` holds then depends on libm. The default
  `calibrate.score_tol=1e-9` decides such ties the same way everywhere; `0` keeps the strict comparison.
- **Data-loader workers are part of the recipe.** Batches are distributed to workers round-robin and each
  worker has its own augmentation stream, so `train.workers` (4) and `confidence_split.oof.workers` (2)
  determine which augmentation each sample receives. The machine profile's `workers` only affects
  validation/test loaders.
- **Determinism.** Seeds are fixed, cuDNN runs in deterministic mode, and stages 5-6 are plain Python with a
  fixed summation order. Logits computed on different hardware (CPU vs GPU, TF32) can differ slightly.

## Google Colab

`scripts/colab_ctl.py` drives a Colab GPU VM from a local machine through the `colab` command-line client:

```bash
uv run python scripts/colab_ctl.py up -s thesis --gpu L4        # VM + code + uv sync --frozen + data (SHA-256 checked)
uv run python scripts/colab_ctl.py run -s thesis --job final --stop-after -- run profile=colab
uv run python scripts/colab_ctl.py follow -s thesis --job final   # reattach to the log
uv run python scripts/colab_ctl.py stop -s thesis                 # always release the VM (compute units)
uv run python scripts/colab_ctl.py status -s thesis               # sessions, saved endpoint, unit usage
uv run python scripts/colab_ctl.py keepalive -s thesis --minutes 30   # ping an idle VM (Colab ends idle sessions)
rclone --config "$RCLONE_CONF" copy "$THESIS_FINAL_REMOTE/runs/<folder>" runs/<folder>  # fetch a finished run
```

It needs `RCLONE_CONF` pointing to an rclone config whose remote holds the BE data bundle, built
deterministically with `scripts/make_data_bundle.py` (its SHA-256 is pinned in `configs/profile/colab.yaml`).
Jobs run detached on the VM with a watchdog (`--max-hours`, default 8, exit code 124); run folders are synced
after every seed and every OOF fold, and the job log and exit code are copied to
`<remote>/jobs/<session>/<job>/`. If the `colab` client loses the session while the VM keeps running, `follow`
switches to watching the remote copies and `--stop-after`/`stop` release the VM by its saved endpoint. As a last
resort: `colab sessions`, then `colab stop -s <endpoint>`.

## Tests

```bash
uv run pytest -q                    # synthetic dataset; a few minutes on a laptop CPU
RUN_SLOW=1 uv run pytest -q         # + reproducibility with 2 data-loader workers
uv run --extra app pytest -q tests/app   # simulation and validation app (app/README.md)
uvx ruff@0.17.6 check . && uvx ruff@0.17.6 format --check .
```

The tests build a small synthetic dataset in the RAM-H1200 layout and cover configuration validation, the
x86-exact resize (golden digests), augmentation and loader determinism, learning-rate schedules (golden
values), bit-identical retraining, resume logic, confidence-split weights, calibration and evaluation
(golden values), the `run` and `predict` commands, and the Colab job runner. Tests that need the real
dataset are skipped when it is not present.

## Repository layout

```
configs/                 final.yaml + backbone/, augment/, profile/
src/thesis_final/
  config.py              layered YAML + schema validation
  data/                  records, x86-exact resize, augmentation, dataset and loaders   (stage 1)
  noise/                 confidence-split weights, out-of-fold training                  (stage 2)
  train/                 training per seed                                               (stage 3)
  infer/                 checkpoint -> logits                                            (stage 4)
  calibrate/             temperature scaling + grouped conformal prediction              (stage 5)
  evaluate/              metrics, results.json, report.md                                (stage 6)
  predict/               prediction on new joint images
  figures/               thesis figures of an evaluated run
  compare/               paired bootstrap + Holm: runs vs a base run and vs the benchmark
  cli.py                 python -m thesis_final <command>
scripts/                 check_data.py, make_data_bundle.py, aug_digest.py, colab_ctl.py
app/                     Streamlit simulation: one joint through the model, step by step
tests/                   pytest suite (synthetic data, golden values)
```

## Citation

See [`CITATION.cff`](CITATION.cff). Please also cite the RAM-H1200 dataset as requested by its authors.

## License

Code: [MIT](LICENSE). The RAM-H1200 dataset and anything derived from it (including trained weights) are
subject to the dataset's own license.
