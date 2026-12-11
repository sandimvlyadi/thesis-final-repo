# Simulation app

A Streamlit page that follows one joint through the final model, step by step, with the real image and the real
numbers at every stage. The user interface is in Indonesian; machine-learning terms stay in English.

```bash
uv sync --extra app
uv run --extra app --env-file .env streamlit run app/streamlit_app.py
```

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

## Settings

It reads the same data and run folders as the pipeline (profile `local`, see `.env.example`):

| Setting | Meaning | Default |
|---|---|---|
| `RAM_H1200_ROOT` | `SvdH_BE_Scoring` folder of RAM-H1200 v1; `Segmentation/` and `Metadata.xlsx` are found two levels up | `data/RAM-H1200-v1/SvdH_Scoring/SvdH_BE_Scoring` |
| `THESIS_APP_RUNS_ROOT` | folder with the run folders to offer | the profile's `runs_root` (`runs`) |
| `THESIS_APP_DEFAULT_RUN` | run folder selected first | the first run (by name) with checkpoints |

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

## Layout

- `streamlit_app.py`: entry point and page navigation.
- `pages/simulation.py`: the simulation page (sidebar selection, then the steps in order).
- `steps/`: one module per step, each with `render(ctx)`; `_net.py` and `_out.py` hold what steps 4–8 and 9–12
  share.
- `sim/`: computation without Streamlit.
- `components/`: browser widgets (`st.components.v2`) with their JavaScript.
- `ui.py`: cached loaders, number formatting, the shared position.
- `text_id.py`: all user-facing text.

No data, checkpoints or run outputs are stored in the repository.
