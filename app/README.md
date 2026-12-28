# Simulation and expert validation app

A Streamlit app in three parts: a simulation that follows one joint through the final model, step by step, with the
real image and the real numbers at every stage; a prediction page that grades every joint of an uploaded hand
radiograph; and the expert validation, where experts score joints blind and then review them against the model. The user interface is in Indonesian; machine-learning terms stay in English.

```bash
uv sync --extra app
uv run --extra app --env-file .env streamlit run app/server.py
```

`app/server.py` serves the app through `st.App` and adds three routes: `/masuk` (login), `/keluar` (logout) and
`/api/activity`, which the expert page needs for its timing. `streamlit run app/streamlit_app.py` serves the same
pages without them, so only with the local trial account (see below).

## Accounts and roles

There is no sign-up. Every account is made by a superadmin, the first one from the command line:

```bash
uv run --extra app python scripts/create_user.py USERNAME "Display name" --role superadmin   # asks for a password
uv run --extra app python scripts/create_user.py USERNAME "Display name" --role expert --temporary
```

`--temporary` prints a generated password that must be changed at the first login. Passwords are hashed with
bcrypt and need at least 6 characters. `/masuk` is a plain HTML form outside Streamlit: a good password sets an
HttpOnly session cookie (only its SHA-256 is stored); 5 wrong passwords lock the account for 15 minutes; a session
ends after 60 minutes without activity and after 12 hours at most. A password change ends the account's other
sessions.

| Role | Pages |
|---|---|
| Superadmin | everything: simulation, prediction, validation (trial answers, left out of the analysis), dashboard, accounts |
| Expert | consent and profile once, then the practice hand, then the patient list; no simulation and no prediction, so that no model output reaches an expert before the blind phase |
| Demo | simulation; prediction; a sample of the expert flow on a throw-away database per browser session; the dashboard without names (experts numbered, a profession shown only if the expert agreed) |

The dashboard shows each expert's progress per priority tier, the practice hand, the median active time per phase
and the last login, plus the versions in use. The accounts page makes accounts with a temporary password shown once,
resets passwords, deactivates accounts and ends their sessions.

## Simulation

Pick a model run, seed, split, patient, visit, hand and joint in the sidebar. The page then shows twelve steps on
one scrolling page:

| Step | Shows |
|---|---|
| 1 Image | the hand radiograph with the 16 joint boxes of the annotation, and the joint ROI as stored |
| 2 Resize & Augmentation | ROI → 224 × 224 (x86-exact bilinear, worked out for a clicked pixel); augmentation examples (training only) |
| 3 Input tensor | x = pixel / 255, shape [1, 1, 224, 224] |
| 4 conv1 | 7 × 7 stride-2 convolution, played position by position: input window × weights, summed into one output cell |
| 5 BatchNorm and ReLU | eval-mode BatchNorm with the running statistics, then ReLU; where μ, σ², γ, β and ε come from |
| 6 Max pooling | 3 × 3 stride-2 window and its maximum, played position by position |
| 7 Residual stages | layer1–layer4, one BasicBlock at a time: either 3 × 3 conv played over every input channel, then BN, + shortcut, ReLU at the cell |
| 8 Global average pooling | 512 × 7 × 7 → 512, one channel's 49 cells added up one by one |
| 9 Linear layer | logits per grade, channel contributions, class activation maps; a note on logit adjustment (training only: prior per grade from `train.json`, offset τ · ln π) |
| 10 Temperature scaling | z / T and softmax; how calibration chose T (NLL of every candidate on the tune half of the validation split, recomputed from `val_logits.npz`) |
| 11 Conformal range | A: APS score of every grade as a running sum; B: every threshold recomputed from the calibration joints (histogram per grade or group, rank ⌈(n + 1)(1 − α)⌉); C: score ≤ threshold, set and range |
| 12 Final result | prediction and range against the dataset grade, for the joint and for every joint of the hand; the joint under every seed of the run |

Every step reads from top to bottom: pictures, then tables, then the full formula in a section that is closed at
first. Steps 4, 6, 7 and 8 are animated (`components/slide_player.js`): the window slides over a pseudo-3D input
stack and the output map fills in, with start/pause, single steps and a speed choice; the animation runs in the
browser and the page hears about the position only on a pause or a click. One position, chosen by clicking a pixel
or a cell, is shared by all steps and mapped onto each feature map. Every formula is written as symbols, then what
each symbol is and where its value comes from, then the numbers substituted. Min-max-scaled pictures of feature maps carry a caption with each map's own range.

## Prediction

The page opens with an upload area and, below it, twenty examples to pick instead. Upload one hand radiograph of
RAM-H1200 (BMP or PNG as in the dataset, any split on disk, any file name), or pick an example; choose the model run and seed
in the sidebar. There is no joint detector, so:

1. The image is matched to a dataset hand pixel for pixel (`sim/predict.py`: candidates of the same image size,
   the file name only orders them). A JPG, or an image that was cropped, resized or edited, is not found and the
   page says why.
2. The joint boxes come from the dataset's annotation. Each joint is cut from the image where the dataset cut its
   ROI (`locate_roi`), resized as the run was trained, and the 16 joints go through the checkpoint on the CPU as one
   batch; temperature and conformal range come from the run's `calibration.json`.
3. `components/predict_view.js` plays the process once per result (boxes appear, each joint is scanned and takes
   its grade colour, then calibration), with a button to skip it; it is skipped when the browser asks for reduced
   motion.
4. The hand is shown with every box labelled with its joint (R, U, MCP-I, PIP-S, …) and coloured by its grade
   (green, yellow-green, yellow, yellow-orange, orange, red for grades 0 to 5; grade 4 does not occur, so orange is
   never drawn), and the hand score, the sum of the 16 grades.
5. A click on a box (or Enter on it) opens a callout joined to the box by a line: grade and its probability, then
   the probability of every grade. The predicted grade's row is filled, the joint's conformal range is a dashed
   frame around its grades and the grades outside it are dimmed; the "Label Dataset" checkbox (on at first)
   outlines the dataset grade's row. The joint crop sits below; a click opens a viewer of it at its own resolution
   with zoom (wheel, buttons), panning, rotation (90° steps and a slider), flips, brightness, contrast and negative.
   The crops are small (median 170 px, 96 % at most 200 px wide in the test split), so the viewer scales the crop up
   3x once with the browser's high-quality resampling; that smooths the picture but adds no detail. The viewer
   changes only the display, never the prediction.

The examples are the test hands of the selected run and seed that the model graded best: the 30 best by the run's
`predictions.csv` (most joints exactly right, then the smallest error of the hand score, then the most eroded
joints, then confidence; hands graded 0 everywhere are left out), graded again on the CPU as the page does and
ranked again (the first 20 are shown), so that an example shows what its caption says. A joint whose top two grades are almost tied can flip
between the run's GPU logits and the CPU: the final run's best hand by `predictions.csv` drops to sixth this way.
This takes a few seconds once per run and seed.

The numbers equal the run's stored logits up to the CPU-vs-GPU differences described below. An upload stays in
memory and is not written anywhere.

## Where the numbers come from

- **Steps 1–3** read the files of the dataset and resize them with the pipeline's own function, so the 224 × 224
  image is the one the model was given.
- **Steps 4–9** run the run's checkpoint on the CPU, module by module (`sim/forward.py`), keeping every
  intermediate map. These are the numbers inside the network. The runs were inferred on a GPU (TF32 convolutions
  on Ampere), so the CPU logits differ slightly from the stored ones: at most 0.05 per logit over all runs and
  seeds, which can change the predicted grade of a joint whose top two grades are almost tied.
- **Steps 9–12** take the official logits from the run's `s<seed>/<split>_logits.npz` and its
  `s<seed>/calibration.json`, and use the pipeline's own temperature and conformal functions (`sim/official.py`).
  For the test split they equal `predictions.csv` row for row, for every run and seed. Step 9 shows both logits
  side by side.

## Expert validation

The page `/validasi` follows the protocol of the expert validation: every hand is scored in two phases by the same
expert. Phase 1 is blind: the radiograph with its 16 joints, a joint ROI viewer (zoom, pan, brightness and contrast
in the browser), a 0–5 erosion score or "not gradable", and an optional confidence. Submitting locks the scores and
copies the model's outputs for the hand into the database. Phase 2 shows the model: blue (one grade in the
conformal range) or yellow frames, the grade, the probabilities, the range and a switchable 7 × 7 CAM for the
model's grade. For every joint whose blind score differs from the model, the expert keeps or revises the score and
judges the range and the CAM; other joints may be reviewed the same way. Dataset labels are never shown or stored.
Every answer is stored the moment it is given (a score or a phase-2 choice on its click, the free note of the hand when
its field is left), so after a lost connection, a reload or a new login the expert reopens the hand where it was.
Phase-2 answers, the note included, can be changed until the hand is marked finished.

Before the first study hand every expert scores a practice hand through both phases: one hand of the validation
split, chosen with a fixed seed among hands whose grades include 0, 1, 2 and at least one of 3–5. It is stored
with the tier `practice` and never analysed.

The study files live in `THESIS_APP_VALIDATION_DIR`, outside git, and are written once:

```bash
uv run --extra app python scripts/make_priority_list.py    # priority list (fixed seed), from dataset labels only
uv run --extra app python scripts/make_model_outputs.py    # model outputs experts see, checked against predictions.csv
uv run --extra app python scripts/make_practice_hand.py    # the practice hand (fixed seed)
uv run --extra app python scripts/make_model_outputs.py --split val --case CASE \
    --out <validation dir>/model_<run>_s<seed>_practice.npz   # model outputs of the practice hand
```

| File | Content |
|---|---|
| `priority_v1.json` | test-split patients in priority order with a SHA-256 digest; Priority 1 is the shared minimum target |
| `model_<run>_s<seed>.npz` | grade, probabilities, conformal set and range, and the 7 × 7 CAM of every grade, for every test joint |
| `practice_v1.json` | the practice hand with its seed and a SHA-256 digest |
| `model_<run>_s<seed>_practice.npz` | the same outputs for the 16 joints of the practice hand |
| `validation.sqlite` | accounts, sessions, consent and profiles, the answers of both phases with the model snapshot, and an append-only event log |

`validation/store.py` enforces the locking rules whatever the page does, and writes every change to the event log.
Active and idle time come from that log (`validation/timing.py`): the page posts a heartbeat every 15 s while the
tab is visible and the expert is active, and a signal when the tab is hidden or shown; a gap longer than the idle
threshold (120 s by default) or after the tab was hidden counts as idle. Time in the first-use guide (one per phase,
shown once per account and again on "Panduan") is counted apart. Every answer is linked to its context: the
protocol version, the app commit, the model run, seed and weights hash, and the priority-list digest.

For local work, `THESIS_APP_DEV_USER` replaces the login with a trial superadmin of that name, whose answers are
left out of the analysis. Without the study files it opens the simulation alone. Never set it on a server.

### Export and analysis

The superadmin exports the study data from the dashboard ("Ekspor data"), or on the server with
`scripts/export_validation.py`. The export is one zip: CSV files and a `manifest.json` with the versions, the
priority tiers, counts and the SHA-256 of every file. Only expert accounts and study hands go in, by pseudonym
(A01, ...). Superadmin trial hands, the practice hand, names and dataset labels stay out.

| File | Content |
|---|---|
| `experts.csv` | pseudonym, profession, years of experience, SvdH familiarity, consent version and time |
| `hands.csv` | every hand an expert opened: tier, status, start, phase-1 and finish times, free note |
| `phase1.csv` | per expert and joint: blind score (empty = not gradable), confidence, and the model snapshot taken at submit |
| `phase2.csv` | per expert and joint past phase 1: differs, keep or revise, revised score, range judgement, CAM rating |
| `timing_hands.csv`, `timing_joints.csv` | active and idle time per hand and phase, and per joint, at idle thresholds 60, 120 and 300 s |
| `events.csv` | the raw event log of those hands |
| `contexts.csv` | protocol version, app commit, model run, seed, weights hash and priority digest |

```bash
uv run --extra app python scripts/export_validation.py [DB] [--out FILE.zip]
uv run --extra app python scripts/analyze_validation.py FILE.zip|FOLDER [--out DIR] [--margin 0.10] [--n-boot 2000]
```

`analyze_validation.py` joins the dataset labels of the test split and writes `laporan.md` (Indonesian),
`hasil.json`, `konsensus.csv`, `per_ahli.csv` and `per_sendi.csv` (one row per expert and joint). An unpacked
export folder works like the zip; the hashes are checked either way. It follows the protocol's analysis plan
(`validation/analysis.py`):

- Blind scores count once phase 1 is submitted; phase-2 answers only from finished hands. Grades 3–5 are merged
  (five separate grades as a sensitivity analysis); "not gradable" joints are left out and counted.
- Consensus of a joint: the median of the experts' blind scores, the lower middle value for an even count.
- Primary analysis on Priority 1: Krippendorff's α (ordinal, written in-house and checked against Krippendorff's
  published example), mean pairwise expert QWK, mean model–expert QWK, and their difference with a 95% bootstrap CI
  (2,000 draws) against −margin. Priority 1 is one patient, so the bootstrap resamples joints; a per-patient
  bootstrap is added when at least 5 patients of Priority 1 and 2 were scored by every one of those experts.
- With fewer than 2 experts on Priority 1 the primary analysis is not computed. An exploratory version over every
  joint graded by two or more experts, any tier, is always reported.
- Secondary analyses (label vs consensus, coverage, triage, revisions, CAM, time) are reported apart for Priority 1
  and for the other hands.
- Single reader (added 2026-12-29, after the data; descriptive, RUNBOOK section 13): each expert against the
  dataset label and the model on Priority 1, D = QWK(model, expert) − QWK(label, expert) with a joint bootstrap CI,
  no margin.

### Simulated data

`scripts/simulate_validation.py` fills four databases with made-up experts, to see what the export and the analysis
give when experts fill in more or less of the list: `penuh` (all of Priority 1 and 2), `hanya_p1`, `hanya_p2` and
`campuran` (random, with unfinished hands and an expert who stopped after the practice hand). Each expert answers a
given hand the same way in every scenario, so the scenarios differ only in which hands were done.

```bash
uv run --extra app python scripts/simulate_validation.py [--out DIR] [--force]
```

Each `DIR/<scenario>/` (default `<runs root>/validation-sim`) holds `validation.sqlite`, links to the study files,
`ekspor.zip` and `analisis/laporan.md`; `DIR/perbandingan.md` compares the four. The contexts carry the app commit
`simulasi`, so the export is marked `simulated` and the report says so on top. The script refuses the real
validation folder. To look at a scenario in the app, start it with `THESIS_APP_VALIDATION_DIR=DIR/<scenario>`.

## Deploy

The server is a workstation at home: it runs the app in Docker from branch `main`, and a Cloudflare Tunnel brings it
to `https://thesis.home-workstation.my.id`. No port is opened at home and Cloudflare holds HTTPS. Until December
2026 the app ran on a VPS in Germany behind nginx, too far from the experts; the old address was not kept.

| File | Role |
|---|---|
| `Dockerfile` | Python 3.13, the versions of `uv.lock`, but CPU wheels of torch and torchvision; the app commit is passed in as `THESIS_APP_COMMIT` (the image holds no `.git`) |
| `compose.yaml` | one service on `127.0.0.1:8601`, `restart: unless-stopped`, HTTPS cookie, toolbar hidden; `$SVDH_HOME/{data,runs,validation,backups}` as bind mounts |
| `deploy/compose.workstation.yaml` | joins the app to Dokploy's `dokploy-network` as `svdh-app`, where the workstation's cloudflared container runs |
| `deploy/update.sh` | backup, fast-forward to `origin/main`, rebuild, restart; the database is kept |
| `deploy/backup.sh` | daily cron: `scripts/backup_validation.py` (SQLite online backup, integrity check, gzip, 30 days) and rclone to Google Drive |
| `deploy/nginx-thesis.site` | the VPS's nginx site while the app ran there (websocket upgrade, `Host` kept for the login's origin check) |

Layout on the server (`SVDH_HOME=~/svdh`): `repo/` (a clone of this repository), `data/RAM-H1200-v1/` (test and
val of `SvdH_BE_Scoring` and `Segmentation`, `Metadata.xlsx`), `runs/` (the `_done_` runs, among them
`261210212642_done_rtx_final/`), `validation/` (the four study files and `validation.sqlite`) and `backups/`.
`repo/.env` names the home folder and adds the override, so every `docker compose` call in `repo/` (the two scripts
included) uses both files:

```bash
SVDH_HOME=/home/<user>/svdh
COMPOSE_FILE=compose.yaml:deploy/compose.workstation.yaml
THESIS_APP_CONTACT="<email> · <phone>"   # the consent text's contact; not in git, the repository is public
```

```bash
cd ~/svdh/repo && deploy/update.sh                                  # first start and every update
docker compose exec app python scripts/create_user.py NAME "Name" --role superadmin   # the first account
crontab -e    # 0 2 * * * <home>/svdh/repo/deploy/backup.sh >> <home>/svdh/backup.log 2>&1  (the host clock is WIB)
```

The tunnel belongs to Dokploy's cloudflared container; in Cloudflare Zero Trust it has the public hostname
`thesis.home-workstation.my.id` with the service `http://svdh-app:8601`. cloudflared passes the visitor's `Host`
on, so the login's origin check holds, and carries Streamlit's websocket as it is. To check that the tunnel's
network reaches the app: `docker run --rm --network dokploy-network curlimages/curl -s http://svdh-app:8601/_stcore/health`
(answers `ok`).

`THESIS_APP_DEV_USER` together with `THESIS_APP_COOKIE_SECURE` stops the app at start, so the trial account without
login cannot run on the server. The page scripts live in `views/`, not `pages/`: a `pages/` folder next to the
entry point makes Streamlit treat the first run after a start as a v1 multipage app, which showed a "Page not
found" toast for deep links such as `/validasi`.

## Settings

It reads the same data and run folders as the pipeline (profile `local`, see `.env.example`):

| Setting | Meaning | Default |
|---|---|---|
| `RAM_H1200_ROOT` | `SvdH_BE_Scoring` folder of RAM-H1200 v1; `Segmentation/` and `Metadata.xlsx` are found two levels up | `data/RAM-H1200-v1/SvdH_Scoring/SvdH_BE_Scoring` |
| `THESIS_APP_RUNS_ROOT` | folder with the run folders to offer | the profile's `runs_root` (`runs`) |
| `THESIS_APP_DEFAULT_RUN` | run folder selected first | the first run (by name) with checkpoints |
| `THESIS_APP_VALIDATION_DIR` | study files of the expert validation | `<runs root>/validation` |
| `THESIS_APP_DEV_USER` | local trial superadmin, no login (local work only) | not set |
| `THESIS_APP_COOKIE_SECURE` | send the session cookie only over HTTPS (set to `1` behind HTTPS) | not set |
| `THESIS_APP_CONTACT` | researcher contact put in the consent text in place of `{kontak}`; kept out of git (the repository is public). Without it the consent page shows an error instead of the text | not set |

A run is offered when it has `config.yaml` and at least one `s<seed>/calibration.json`. A run without checkpoints
that recalibrated another run's logits (`results.json` → `source_logits.dir`) uses that run's checkpoints and
logits with its own calibration; the other run is found by folder name under the runs root. Each run is shown with
its own recipe (`config.yaml`): input size, resize, normalisation and augmentation.

The server keeps up to two models and six traces (about 60 MB each) in memory. Restart it after editing a helper
module; the browser needs a hard reload after a change to a component's JavaScript.

## Tests

```bash
uv run --extra app pytest -q tests/app
```

The computation in `sim/` is tested on synthetic data: dataset index and ROI provenance, the x86-exact resize of
every pixel, augmentation parameters, the step-by-step forward pass against the model's own forward (random
ResNet-34), and the official numbers worked out by hand. With the real dataset and run folders present, the tests
also check, for every run and seed, the official numbers against `predictions.csv`; for every run with
checkpoints, the trace of the real checkpoint against its stored logits; and that the whole page renders without
an error (default selection, validation split, positions on the edges, a recalibration run). Without them those
tests are skipped.

The prediction tests decode uploads (grey, RGB with equal channels, alpha, non-8-bit), find a hand by its pixels
whatever its file name and reject an edited one, check that every crop equals the dataset's ROI, and grade a hand
with a stand-in model against probabilities, sets and sums worked out by hand; with the real data, a real hand goes
through a real checkpoint and its logits are compared with the stored ones. The example ranking is checked on a
synthetic `predictions.csv` (order, filters, ties) and on a page prediction.

The validation tests cover the priority list, the store's locking rules, the timing, the activity endpoint, the
model-output file, login, sessions, lockout and password changes on synthetic data; with the study files present
they also score and review a whole hand on the expert page, check the consent and practice-hand gates, the dashboard
with and without names, the export button, account creation, and that the demo flow never writes to the study
database, all in a temporary validation folder. The export and analysis tests run the simulation on synthetic hands
(no dataset needed): what the export leaves out, the hash check, each scenario's analysis, and the statistics
against scikit-learn and Krippendorff's published example.

## Layout

- `server.py`: entry point with the login, logout and activity routes; `streamlit_app.py`: page navigation per
  role.
- `views/simulation.py`: the simulation page (sidebar selection, then the steps in order).
- `views/predict.py`: the prediction page (upload, match, grade, then `components/predict_view.js`).
- `views/expert.py`: the expert validation page; `views/consent.py`, `password.py`, `dashboard.py`,
  `accounts.py`: consent and profile, password change, progress, account management.
- `validation/`: priority list, practice hand, store, login and sessions (`auth.py`, `login_page.py`), model
  outputs, timing, progress, activity signals, export, analysis and its report, simulated data.
- `consent/`: the consent text, one Markdown file per version.
- `steps/`: one module per step, each with `render(ctx)`; `_net.py` and `_out.py` hold what steps 4–8 and 9–12
  share.
- `sim/`: computation without Streamlit.
- `components/`: browser widgets (`st.components.v2`) with their JavaScript.
- `ui.py`: cached loaders, number formatting, the shared position.
- `text_id.py`, `text_pred.py`, `text_val.py`: all user-facing text.

No data, checkpoints or run outputs are stored in the repository.
