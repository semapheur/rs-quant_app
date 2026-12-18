# Training models on synthetic L3 data

This guide walks through the whole pipeline, from generating synthetic limit-order-book data to training, evaluating and comparing models, with the exact command for each step. Every command is a `just` recipe (see `scripts/justfile`); the underlying `cargo` command is shown where it helps.

> **Status.** The code was written against Burn 0.22 and has not yet been compiled by its author's tooling. Section 13 lists the places most likely to need a small fix. Run `just check` and `just test` first (Section 3), before generating any data.

## Contents

1. [What the pipeline does](#1-what-the-pipeline-does)
2. [One-time setup](#2-one-time-setup)
3. [Verify the build](#3-verify-the-build)
4. [Smoke test](#4-smoke-test)
5. [Step 1: generate data](#5-step-1-generate-data)
6. [Step 2: check the data](#6-step-2-check-the-data)
7. [Step 3: train the supervised baseline](#7-step-3-train-the-supervised-baseline)
8. [Step 4: self-supervised pretraining](#8-step-4-self-supervised-pretraining)
9. [Step 5: read the frozen-representation evaluation](#9-step-5-read-the-frozen-representation-evaluation)
10. [Step 6: transfer test (held-out simulator model)](#10-step-6-transfer-test-held-out-simulator-model)
11. [Tuning and experiment design](#11-tuning-and-experiment-design)
12. [Performance and GPU](#12-performance-and-gpu)
13. [Troubleshooting](#13-troubleshooting)
14. [Limitations](#14-limitations)
15. [Command cheat sheet](#15-command-cheat-sheet)
16. [Appendix: formats and definitions](#16-appendix-formats-and-definitions)

---

## 1. What the pipeline does

```
lob-sim models ──► lob-gen ──► data/ep-*  ──► lob-report ──► data/report/
(4 mechanisms)    (headless)   L3 events      (integrity +      report.md
                               + latents      stylized facts)
                                   │
                                   ▼
                               lob-ml ──► runs/<name>/   model.bpk, run.json, metrics.json
                      (features, training, frozen-representation evaluation)
```

| Crate | Role |
|---|---|
| `lob-core` | The order book (matching engine). Shared with the visualisation app. |
| `lob-sim` | The four market models: Stylized, Hawkes, Agent-based, Queue-reactive. Shared with the app. |
| `lob-proto` | Parameter schema (`ModelConfig`), wire types, and the statistics used by both the live panel and the batch report. |
| `lob-data` | On-disk episode format, writer, reader, and a book replay that rebuilds the book from events. |
| `lob-gen` | Headless generator: seeds, parameter randomisation, health checks, parallel episodes. |
| `lob-report` | Dataset quality report: integrity check, stylized facts per model, dataset card. |
| `lob-ml` | Burn 0.22 training: features, supervised and masked objectives, evaluation suite. |

The visualisation app (`server`, `ui`) is unchanged by the ML pipeline. The two share the simulator code, so what you see in the app is what generates the training data.

**What a trained model is tested on.** Because the simulator knows its own hidden state (fundamental value, volatility multiplier, excitation levels...), the pipeline can test whether a learned representation captures that state. That is impossible on real data and is the main advantage of a synthetic dataset.

---

## 2. One-time setup

Complete this checklist once.

- [ ] **Rust 1.95 or newer.** Burn 0.22 requires it. Check with `rustc --version`; update with `rustup update`.
- [ ] **`just`** installed, and the justfile reachable. Recipes assume they run from the repository root (the existing `build` recipe does too), so invoke them the way you already invoke `dev-server`.
- [ ] **Same shell as your other recipes.** The recipes use POSIX shell syntax. On Windows use the shell your existing recipes already run in (Git Bash or WSL).
- [ ] **Workspace members.** The root `Cargo.toml` must list the new crates:
  ```toml
  members = [
    # ...existing members...
    "lob-data", "lob-gen", "lob-report", "lob-ml",
  ]
  ```
- [ ] **`lob-sim` depends on `lob-proto`.** In `lob-sim/Cargo.toml`:
  ```toml
  lob-proto = { path = "../lob-proto" }
  ```
- [ ] **Cancel events carry details.** In `lob-core/src/lib.rs`, the L3 log needs the side, price and quantity of a cancelled order:
  ```rust
  // enum Event
  Cancelled { id: OrderId, side: Side, price: Price, quantity: Quantity },

  // Book::cancel
  Some(idx) => {
    let n = self.nodes[idx as usize];
    self.remove(idx);
    out.push(Event::Cancelled { id, side: n.side, price: n.price, quantity: n.quantity });
    true
  }
  ```
- [ ] **Edition.** The new `Cargo.toml` files say `edition = "2021"`. Change them if the rest of the workspace uses a different edition.
- [ ] **Default build target.** If `.cargo/config.toml` forces a non-native target (for example `wasm32`), the headless tools will not run. Check it, or pass `--target <your-host-triple>`.
- [ ] **Optional GPU.** Training runs on Burn's pure-Rust CPU backend by default. For a GPU, see [Section 12](#12-performance-and-gpu).

---

## 3. Verify the build

```
just check     # compiles every crate, including the UI for wasm
just test      # runs all unit tests (UI excluded)
```

Do not skip `just test`. Several tests guard the properties the whole pipeline depends on:

| Test | What it protects |
|---|---|
| `lob-gen`: `same_seed_gives_identical_files` | Episodes are reproducible. |
| `lob-gen`: `logs_replay_cleanly` | The event log is a faithful, consistent record: replaying it never hits an impossible event or a crossed book. |
| `lob-ml`: `rows_do_not_see_the_future` | Feature rows use only events up to their own timestamp (no leakage). |
| `lob-ml`: `holdout_puts_every_episode_of_the_kind_in_test` | The held-out-model split really holds the model out. |
| `lob-ml`: `device_batches_match_host_batches` | Gathering batches on the device gives exactly the values of the simple host implementation. |
| `lob-ml`: `round_trip_and_staleness` (cache) | The feature cache reads back what was written and is ignored when the episode changes. |
| `lob-proto`/`lob-ml`: statistics and probe tests | The estimators recover known answers. |

If `logs_replay_cleanly` fails, **stop**: the data would be wrong. The failure message names the simulator model and the problem.

---

## 4. Smoke test

A tiny end-to-end run in separate folders (`data-smoke/`, `runs-smoke/`) that confirms every stage works. It takes a few minutes.

```
just smoke
```

It generates 8 short episodes, runs the quality report, then trains the supervised and masked models for 100 steps each. Expect:

- `lob-gen` prints one line per episode ending in `ok` or `FLAGGED: <reason>`.
- `lob-report` ends with `replay errors: 0, crossed adds: 0`.
- Both training runs finish with a table of probe results and `saved model.bpk, run.json and metrics.json`.

The numbers from the smoke test mean nothing; only that it completes does. Delete it afterwards with `just data=data-smoke runs=runs-smoke clean-ml`.

---

## 5. Step 1: generate data

```
just gen
```

Equivalent to:
```
cargo run --release -p lob-gen -- --out data --model all --episodes 64 \
  --duration 300 --warmup 60 --seed 1 --randomize "jitter:0.3" --latent-hz 10
```

### Settings

Override any of these before the recipe name, for example `just episodes=200 duration=600 gen`.

| Setting | Default | Meaning |
|---|---|---|
| `data` | `data` | Output folder. |
| `episodes` | `64` | Number of independent episodes. |
| `duration` | `300` | Seconds of simulated time **recorded after the warm-up**. |
| `warmup` | `60` | Seconds simulated first so the book can fill. Still logged (see below). |
| `seed` | `1` | Base seed. Episode seeds derive from `(seed, episode index)`. |
| `gen_model` | `all` | `all` cycles through the four models; or `stylized`, `hawkes`, `agents`, `queue-reactive`. |
| `randomize` | `jitter:0.3` | How parameters vary between episodes (below). |
| `latent_hz` | `10` | Grid rows per simulated second. 10 means 100 ms steps. |

### Parameter randomisation (`randomize`)

Each episode draws its own parameter set, so models cannot overfit to one simulator setting.

| Value | Behaviour |
|---|---|
| `none` | Every episode uses the base parameters (only the seed differs). |
| `jitter:0.3` | Each parameter is multiplied by `exp(0.3 × N(0,1))` around its base value. A parameter at 0 stays 0, so a switched-off feature stays off. |
| `full` | Every parameter is drawn from its whole allowed range (log-uniformly where the range spans decades). Many episodes will be unhealthy; expect retries. |

### Scenarios

To base the data on one of the app's scenarios (the dropdown in the control panel):

```
just gen-preset "Flash crash"
```

The scenario applies to the models that have it; the others use defaults. For example `Flash crash` exists only for Stylized, so combine it with `gen_model=stylized`.

### Health checks and retries

After each episode the generator checks, over the recorded window:

- at least 0.5 trades per second;
- neither side of the book empty more than 5% of the time;
- the mid price stays within 5% to 95% of the price grid;
- the spread never exceeds 500 ticks.

An unhealthy episode is regenerated with new parameters, up to 3 times (`--retries`). If it still fails it is kept and flagged. Flagged episodes are skipped by training unless you pass `--include-flagged`.

The generator prints a progress line as each episode finishes, and a throughput summary at the end (episodes per second, millions of events per second, thread count). Use it as your baseline when you try the speed-ups in [Section 12](#12-performance-and-gpu).

### What gets written

```
data/
  run.json                 summary of the run and every episode's health
  ep-000000/
    manifest.json          model, exact parameters, seed, versions, health verdict
    events.bin             L3 events (add, cancel, trade), 32 bytes each
    latents.bin            observed and hidden state on the 100 ms grid
    features-v1.bin        feature cache, created by the first training run (Section 12)
  ep-000001/ ...
```

**The log starts from an empty book at time 0 and includes the warm-up.** Replaying the events from the start rebuilds the exact book at any time. Training code skips the warm-up for samples (it uses `manifest.warmup_s`) but still replays through it.

### Sizing

Each event is 32 bytes. Event rates differ by model, so measure rather than guess: after a small run, `data/run.json` lists `n_events` per episode. Disk use is roughly `events × 32 bytes`. Training loads features for every episode into memory (about 0.7 MB per 360-second episode), so thousands of episodes are fine; use `--max-episodes` on `lob-ml` if you want a subset.

A reasonable first dataset is `just episodes=64 gen` (16 episodes per model). For a meaningful transfer test you want at least 3 to 4 episodes per model after unhealthy ones are dropped, and ideally 20 or more.

---

## 6. Step 2: check the data

### 6a. Read the generator summary

The `gen` output lists each episode. Scan for `FLAGGED` lines. A few flagged episodes under `full` randomisation are normal. If an entire model is flagged, its default parameters are probably producing a degenerate market, which is worth knowing before training anything.

### 6b. Run the quality report

```
just report          # writes data/report/report.md, report.json, episodes.csv
just report-show     # prints the dataset card
```

Equivalent to `cargo run --release -p lob-report -- data --interval 1s`. Change the return-sampling interval with `just interval=500ms report`.

**The report exits with an error if the event logs are inconsistent.** That also stops `just pipeline`.

### 6c. Read the dataset card

| Section | What to check |
|---|---|
| **Integrity** | Must read **OK** (0 inconsistent events, 0 crossed-book adds). If not, do not train. |
| **Overview** | Episode counts per model, event totals, disk size. |
| **Stylized facts** (per model) | Each fact shows `median [10th, 90th percentile]`, a reference range, and the share of episodes inside it. |
| **Other measurements** | Spread, queue length, trade rate and similar, with no pass/fail range. |
| **Average book shape** | Resting quantity by distance from the best price. |
| **Parameter coverage** | Min, median and max of each parameter that varied. Shows whether randomisation covered the space. |

The stylized facts measured: tail heaviness (kurtosis, Hill index), return autocorrelation, volatility clustering, order-sign memory (lag-1 value and a power-law decay exponent), price-impact exponent, volume and absolute-return correlation, order-to-trade ratio.

**The reference ranges are heuristic**, taken from general microstructure literature, not calibrated to any real market. Treat a low pass rate as a prompt to look, not as proof of a bug. They are defined in `lob-report/src/reference.rs`, so change them if you disagree.

Predictions worth checking (they are expectations from the model designs, not guarantees):

- **Stylized** should show heavy tails and volatility clustering, but a poor order-flow memory fit: its persistence rule decays geometrically, not like a power law.
- **Hawkes** should do better on order-flow memory.
- **Queue-reactive** has no hidden state, so it appears in the report but is skipped by the latent probes later.

`episodes.csv` has one row per episode with every metric and every parameter value, for plotting parameter against statistic.

### 6d. Fix and regenerate if needed

If a model is clearly off, change its parameters in the app's schema (`lob-proto/src/model.rs`) or use `randomize=none` with a preset, then rerun `just gen` and `just report`. Regenerating with the same `seed` and settings reproduces the same data.

---

## 7. Step 3: train the supervised baseline

```
just train-supervised
```

Equivalent to:
```
cargo run --release -p lob-ml -- train data --objective supervised \
  --out runs/supervised --window 50 --horizon 10 --steps 2000 --seed 1
```

### What it does

1. **Loads and featurises** every healthy episode. Each 100 ms step becomes a row of 47 features (Appendix B), built by replaying the log. Row `T` uses only events up to `T`.
2. **Splits by episode** into train, validation and test (about 70 / 15 / 15). Never by sample, because neighbouring windows are nearly identical.
3. **Fits normalisation and label thresholds on the training episodes only.**
4. **Trains** a small 1D convolutional network on windows of `window` steps to predict the mid-price move `horizon` steps ahead, as 3 classes (down, flat, up) plus a regression head. Adam with a cosine learning-rate schedule.
5. **Evaluates** on validation every 250 steps, keeps the best checkpoint, then reports validation and test.
6. **Runs the frozen-representation evaluation** (Section 9) and saves the model.

### Settings

| Setting | Default | Meaning |
|---|---|---|
| `window` | `50` | History per sample in steps. 50 steps at 100 ms is 5 seconds. |
| `horizon` | `10` | How far ahead the label looks, in steps. 10 steps is 1 second. |
| `steps` | `2000` | Training steps (batches). |
| `batch` | `64` | Samples per step. Raise it on a GPU (Section 12). |
| `lr` | `1e-3` | Peak learning rate (cosine decay to 5% of it). |
| `seed` | `1` | Seeds the split, initialisation and batches. |
| `precision` | `f32` | `f32`, `bf16` or `f16` (Section 12.6). |
| `gpus` | `1` | GPUs to train on in parallel (Section 12.8). |
| `pool`, `pool_steps`, `eval_episodes` | `0`, `200`, `0` | Streaming (Section 12.7). |

Extra flags of `lob-ml train` that the recipes do not expose (pass them by running `cargo run` directly, or add them to `train_args` in the justfile): `--loss-scale 1`, `--channels 64`, `--embed 64`, `--flat-frac 0.34`, `--reg-weight 0.1`, `--eval-every 250`, `--max-episodes N`, `--include-flagged`, `--no-cache`.

### Output

```
runs/supervised/
  model.bpk       weights (Burnpack format)
  run.json        architecture, normalisation, label thresholds, exact train/val/test episodes
  metrics.json    validation and test results, plus the evaluation suite
```

### Reading the result

The console prints, for validation and test:

```
accuracy 0.402 (majority 0.340, imbalance rule 0.371), move corr 0.153, n 52000
```

| Number | Meaning |
|---|---|
| `accuracy` | Share of windows classified correctly. |
| `majority` | Accuracy of always guessing the most common class. With the default `flat_frac` of 0.34 the classes are roughly balanced, so this is near 0.34. |
| `imbalance rule` | A trivial rule: predict up if the top-5 order-book imbalance is positive, down if negative. |
| `move corr` | Correlation between the model's move estimate and the true scaled move. |

The baseline only shows it learned something if it **beats the imbalance rule**, not just the majority class. If it does not, the likely causes are too little data, too few steps, or a horizon where price moves are mostly noise for that simulator. Try more episodes, `steps=5000`, or a shorter `horizon`.

The numbers above are an illustration of the format, not a promise of what you will get.

---

## 8. Step 4: self-supervised pretraining

```
just train-masked
```

Equivalent to `cargo run --release -p lob-ml -- train data --objective masked --out runs/masked ...`.

### What it does

No labels are used. In each window, spans of steps are hidden (features zeroed and a mask channel set), and the network must rebuild every feature at the hidden steps from the surrounding context. By default 30% of the steps are hidden, in spans of 8 steps (`--mask-ratio`, `--mask-span`).

The encoder is the same type as in the supervised run, so the two sets of representations can be compared directly in Section 9.

### Reading the loss

```
step  1000/2000  masked loss 0.4310  lr 4.9e-04
  val @ 1000: masked loss 0.4720 (1.0 = no better than predicting the mean)
```

Inputs are standardised, so predicting the mean for hidden steps scores **1.0**. Anything below 1.0 is real reconstruction skill. The best checkpoint is the one with the lowest validation loss.

A low masked loss does not by itself mean a good representation. Book levels change smoothly, so some hidden steps can be interpolated from their neighbours. The real test is Section 9. If the loss is far below 1.0 but the probes show no gain over the random encoder, make the task harder (`--mask-span 16`, `--mask-ratio 0.5`).

---

## 9. Step 5: read the frozen-representation evaluation

Every training run ends with the same evaluation, and `just probe <run>` repeats it later. The encoder is frozen and simple linear (ridge) probes are fitted on its output. This is the fair way to compare a supervised encoder with a self-supervised one.

Three sources are compared in every row:

| Source | What it is |
|---|---|
| **encoder** | The trained encoder. |
| **random** | An untrained encoder of the same shape. Random convolutional features are surprisingly strong, so a trained encoder must beat this. |
| **raw** | Hand-made features: the last feature row plus the window mean. No network. |

### Direction probe

```
direction probe on frozen representations (accuracy):
evaluated on               n  majority   encoder    random       raw
validation             52000     0.340     0.395     0.371     0.380
test                   51000     0.339     0.392     0.369     0.377
```

(Illustrative numbers.) A linear classifier is fitted on the training windows and scored on held-out windows. Read it as:

- `encoder` above `random` **and** `raw`: the training added something a linear probe can use.
- `encoder` about equal to `random`: the training taught little.
- `encoder` below `raw`: the encoder discards information the raw features had.

### Latent-recovery probes

```
latent recovery (R-squared on held-out episodes):
model              latent       encoder    random       raw   fitted on
Hawkes order flow  exc_buy        0.612     0.480     0.455   train episodes
Agent-based        fund           0.350     0.190     0.205   train episodes
```

(Illustrative.) For each simulator model that has hidden variables, a ridge regression predicts that hidden variable from the representation. R² is measured on test episodes: 1 is perfect, 0 is no better than the mean.

| Simulator model | Hidden variables |
|---|---|
| Stylized | `fund` (hidden fair value), `vol_mult` (volatility multiplier) |
| Hawkes order flow | `exc_buy`, `exc_sell` (excitation levels) |
| Agent-based | `fund`, `trend`, `flow`, `vol_est` |
| Queue-reactive | none (skipped) |

Read the **gain over `random` and `raw`**. A large R² with no gain only means the variable is easy to read off the book. A hidden variable the book barely reflects (for example a fair value the market has not yet moved toward) caps what any model can recover, so a small R² is not necessarily a bad model.

---

## 10. Step 6: transfer test (held-out simulator model)

A model is only useful if it works on markets it was not trained on. Hold one simulator model out entirely:

```
just train-holdout hawkes              # masked objective
just train-holdout hawkes supervised   # supervised objective
just holdout-all                       # every model in turn, masked
just holdout-all supervised
```

Models: `stylized`, `hawkes`, `agents`, `queue-reactive`. Output goes to `runs/<objective>-no-<model>/`.

### What changes

- Training and validation use only the **other** models.
- The test set is **every episode of the held-out model**.
- Normalisation and label thresholds are fitted on the training models only.
- The direction table has two rows: `validation` (in-distribution) and `test (held-out <model>)`.
- Latent probes for the held-out model have no training episodes, so the probe is fitted on **half of its episodes and scored on the other half**; the `fitted on` column says so. This measures whether the representation exposes the hidden state, not whether the probe transfers.

### Reading it

Compare the `validation` and `test (held-out ...)` rows:

- Similar accuracy: the representation is not tied to the training models.
- Large drop on the held-out model: it learned quirks of the models it saw.

Run `holdout-all` for the supervised and masked objectives and compare them. The question to answer is whether self-supervised pretraining holds up better on an unseen mechanism than supervised training does. Needs episodes of all four models, plus at least 3 usable episodes of the others, so generate with `gen_model=all`.

---

## 11. Tuning and experiment design

### Parameters that matter most

| To explore | Change |
|---|---|
| Longer prediction horizon | `just horizon=50 train-supervised` (5 seconds ahead) |
| More context | `just window=100 train-supervised` |
| Longer training | `just steps=8000 train-masked` |
| More diverse data | `just episodes=200 randomize=full gen` |
| Capacity | run directly with `--channels 128 --embed 128` |
| Harder masking | run directly with `--mask-span 16 --mask-ratio 0.5` |

Run recipes into different folders to keep experiments apart: `just runs=runs-exp2 horizon=50 train-supervised`.

### Run with several seeds

One run is one sample. Change the seed (`just seed=2 train-masked`) and compare across at least three. Differences smaller than the spread between seeds are noise. Note that `seed` also changes the episode split, which is part of the variation you want to see.

### Do not compare across different splits by accident

Two runs are directly comparable only if they use the same data, `seed`, `window` and `horizon`. `run.json` records the exact episodes in each split.

### Faster or GPU training

See [Section 12](#12-performance-and-gpu). In short: `LOB_ML_FLAGS="--features wgpu" just batch=512 lr=2e-3 train-masked`.

### Re-evaluate a saved run

```
just probe masked            # re-runs the Section 9 tables on runs/masked
just metrics supervised      # prints runs/supervised/metrics.json
```

### Everything in one go

```
just pipeline
```

Runs `gen`, `report`, `train-supervised` and `train-masked` in order, and stops if the data fails its integrity check. Follow it with `just holdout-all` and `just holdout-all supervised` for the transfer comparison.

---

## 12. Performance and GPU

### 12.1 What runs where

| Stage | Runs on | Parallelism | Notes |
|---|---|---|---|
| Data generation (`lob-gen`) | CPU | One episode per thread, all cores by default | Sequential inside an episode (see 12.2). |
| Quality report (`lob-report`) | CPU | One episode per thread | |
| Featurising episodes (replaying the log) | CPU | One episode per thread | Cached after the first run (12.3). |
| Building each training batch | GPU | Whole batch at once | Data stays on the device (12.4); when it does not fit, pools of episodes are streamed through it (12.7). |
| Training: forward, backward, optimiser | GPU with a GPU build, otherwise CPU | Across the batch, and optionally across several GPUs (12.8) | Can run in bf16 or f16 (12.6). |
| Evaluation and embeddings | GPU | Batches of 1024 | |
| Ridge probes | CPU | | Small matrices (at most about 100 columns); moving them to the GPU would cost more than it saves. |

### 12.2 Data generation

**Why this is not a GPU job.** Each simulated event depends on the book left by the previous one: matching walks price levels and linked lists of orders, cancels pick a live order by rejection sampling, and ids are looked up in a hash map. That is branchy, pointer-chasing, sequential work, the opposite of what a GPU does well. The parallelism that does exist is across episodes, which `lob-gen` already uses on every CPU core.

A GPU simulator is possible: store each book as fixed-size arrays and step tens of thousands of books in lock-step. It would mean rewriting the matching engine and all four models in that restricted form, and it would no longer be the code the app teaches with. Consider it only if CPU generation becomes the bottleneck at millions of episodes. Until then the lever is CPU throughput.

**What to do.**

1. **Measure first.** `lob-gen` prints a summary line such as `212.4s on 16 threads: 0.30 episodes/s, 0.85 M events/s`. Note it before changing anything.
2. **Fastest CPU code.** Add this to the root `Cargo.toml`:
   ```toml
   [profile.fast]
   inherits = "release"
   lto = "fat"
   codegen-units = 1
   ```
   then `just profile=fast gen`. This normally gives a modest gain on scalar code like the simulator, at the cost of a longer compile. It has not been measured here; compare the throughput line. The same `profile=fast` works for every recipe that runs a tool (`report`, `train-*`).
3. **Threads.** `lob-gen` uses every logical core. When generating while something else is training, leave a core or two free by running `cargo run -p lob-gen -- --threads 12 ...` directly.
4. **Disk.** Events are 32 bytes each and written in large buffers. Generate to a local SSD rather than a network drive.
5. **Scaling.** Throughput should scale close to linearly with cores until memory bandwidth or disk limits it. If it does not, the episodes are probably waiting on I/O.

### 12.3 The feature cache

Replaying an episode's log into features is CPU work, and every training run (and each held-out-model run) used to repeat it. Features do not depend on the window, horizon or any training setting, so they are computed once and stored as `features-v1.bin` next to each episode.

```
just cache-features      # optional: build all caches up front
```

The first training run builds any missing cache automatically. A cache is ignored and rebuilt when its episode is regenerated (it is keyed on the seed, event counts and the size and modification time of `events.bin`). Use `--no-cache` to bypass it. If you change `features.rs`, bump `FEATURE_VERSION` in `cache.rs` so old caches are not reused.

### 12.4 GPU training

**Build for a GPU.** Training uses Burn's CPU backend by default. Add a GPU backend with `LOB_ML_FLAGS`:

```
LOB_ML_FLAGS="--features wgpu" just train-masked     # Vulkan, Metal or DirectX 12
LOB_ML_FLAGS="--features cuda" just train-masked     # NVIDIA
```

Burn picks the first enabled backend, GPUs before CPUs; set `BURN_DEVICE` to choose explicitly (see the Burn documentation for the accepted values).

**How data reaches the GPU.** Building each batch on the host and uploading it every step leaves a GPU waiting on the CPU. Instead, all normalised feature rows of all episodes are uploaded once as one tensor, and each batch is gathered on the device from a list of row indices. The per-step host work is only choosing those indices. The results are identical (a test checks the device gather against the plain host version).

**Device memory.** Each training device holds one copy of the training features and the evaluation device holds another:

```
bytes ≈ copies × total_steps × 47 × bytes_per_float      copies = training devices + 1
total_steps = episodes × (warmup + duration) × latent_hz
bytes_per_float = 4 (f32) or 2 (bf16, f16)
```

For 1000 episodes of 360 s at 10 Hz that is 3.6 million steps, about 0.7 GB per copy in f32 (0.35 GB in bf16), so 1.4 GB in total on one GPU, plus the (small) network and activations. If the data does not fit, stream it (12.7) instead of dropping episodes.

**Batch size and learning rate.** A batch of 64 is too small to keep a GPU busy. Use 512 to 2048 and raise the learning rate, as a starting point by a factor of 2 to 3 for an 8x larger batch:

```
LOB_ML_FLAGS="--features wgpu" just batch=512 lr=2e-3 train-masked
```

Check the validation numbers afterwards; a larger batch is not automatically better, and the right learning rate has to be found by trying.

**Measuring the gain.** Each log line now ends with `samples/s`. It is read at points where the program waits for the device, so it is a fair figure. Run the same recipe with and without `LOB_ML_FLAGS` and the same settings and compare. The default network is small (64 channels), so on the CPU the per-step overhead can dominate and the gap may be modest; the GPU's advantage grows with batch size and channels. Measure rather than assume.

**Determinism.** Seeds fix the split, the initialisation and the batch order, but GPU kernels may not be bit-for-bit repeatable from run to run or across devices. Compare results across several seeds rather than expecting identical numbers.

### 12.5 Running experiments in parallel

```
just holdout-all-parallel              # four held-out-model runs at once, masked objective
just holdout-all-parallel supervised
```

Each run goes to `runs/<objective>-no-<model>/` and writes a log to `runs/logs/`. The recipe returns a failure status if any run failed.

When it helps: a small model does not saturate a GPU, so running several side by side raises total throughput. When it does not: if one run already uses the whole GPU, or the CPU cores are busy generating data. Each run keeps its own copy of the data on the device, so memory use is multiplied by the number of runs; with four runs, divide the per-run budget in 12.4 by four. For several seeds of one configuration, start separate `cargo run` commands the same way.

### 12.6 Reduced precision (bf16 and f16)

```
just gpu_backend=cuda precision=bf16 train-gpu
```

or `--precision bf16` on `lob-ml train`. Settings: `precision` (`f32`, `bf16`, `f16`) and `loss_scale` (default 1).

**What this is, and is not.** Burn 0.22 has no automatic mixed precision. What it has is a default float type per device: configure it before any tensor exists and every tensor, parameter and optimiser state on that device uses it. So this is *reduced-precision training*, not classic mixed precision with float32 master weights. The consequence is that very small weight updates can be lost to rounding. That is why a half-precision run must be checked against an f32 run before you trust it (see below).

| Type | Notes |
|---|---|
| `f32` | The default. Reference results. |
| `bf16` | Float32's range with 8 bits of precision. Recommended; needs no loss scaling. |
| `f16` | More precision but a small range, so gradients can underflow or overflow. Experimental. Use `loss_scale=128` or similar, and expect to tune. The optimiser's epsilon is raised to 1e-4 automatically (the default underflows to zero in f16). |

**Hardware.** Half precision needs a GPU build. On the CPU backend training stops at the start with a message saying the device cannot compute in that type; use `f32` there.

**Loss scaling** multiplies the loss before the backward pass so small gradients survive in f16. The Adam optimiser is insensitive to the overall gradient scale, so no unscaling step is needed.

**Divergence guard.** Every 50 steps the loss is read back; if it is NaN or infinite, training stops with advice instead of running on.

**Benefits.** Data memory on the device halves (12.4), and GPUs with fast half-precision units run the convolutions faster. The effect on speed for the small default network is likely modest; measure with the `samples/s` figure.

**Where precision does not apply.** The ridge probes run on the CPU in f64, and everything read back from the device is converted to f32 first. Checkpoints are stored in the training type, and `run.json` records it so `just probe` reloads them correctly.

**Validate before trusting it.** Train the same configuration in `f32` and `bf16` with the same seeds and compare the final tables (the masked loss, the direction probe, the latent R²). If the difference is smaller than the spread you see between seeds, the half-precision result is fine; if it is larger, stay on f32.

### 12.7 Streaming data

Use this when the training data does not fit on the device, or in memory.

```
just gpu_backend=cuda pool=200 pool_steps=300 eval_episodes=32 train-gpu
```

| Setting | Default | Meaning |
|---|---|---|
| `pool` | `0` (off) | Training episodes kept in memory and on every device at a time. |
| `pool_steps` | `200` | Steps to train on a pool before swapping in a fresh random one. |
| `eval_episodes` | `0` (all; 32 when streaming) | Cap on the episodes per split part used for evaluation and probes. |

**How it works.** Loading is "light": for every episode only the small data stays in memory (the normalisation sums, the mid price per step and the hidden latents, about 30 KB for a 360 s episode). The large feature matrices (about 0.7 MB) are read from the feature cache only for the episodes in use. Every `pool_steps` steps the old pool is freed, a fresh random pool is loaded from the cache in parallel and uploaded to each device, and training continues on it. Peak memory is one pool, not the dataset.

**Requirements.** The feature cache must exist and be enabled (`--no-cache` is rejected). The first run builds it, which means featurising every episode once; run `just cache-features` beforehand to do that explicitly.

**Choosing the settings.**

- Make the pool as large as memory allows. Batches drawn from a small pool are more correlated, which makes training noisier.
- Make `pool_steps` large enough that the pause while a pool is swapped (a few seconds of loading and uploading) is a small part of the time spent on it. Training does not overlap the swap with computation.
- Roughly, host memory ≈ `(pool + 3 × eval_episodes) × 0.7 MB`, and each device needs the same amount in f32 (half in bf16 or f16).

**What differs from resident mode.**

- The normalisation uses every training episode (exact, from the stored sums).
- The label thresholds are fitted on the first 128 training episodes.
- Evaluation, the direction probe and the latent probes run on a bounded, reproducible subset of each split part (`eval_episodes`), and the probes are fitted on a subset of the training episodes. Results are therefore not directly comparable with a run that used every episode. The cap is recorded in `run.json`, and `just probe` reuses the same subset.

**Limit.** The small per-episode data stays resident for every episode, so memory still grows slowly with the number of episodes (about 30 KB each; a million episodes would need about 30 GB).

### 12.8 Multiple GPUs (optional, untested)

```
just gpu_backend=cuda gpus=2 batch=1024 lr=2e-3 train-gpu
```

or `--gpus 2`. You only need this if you have more than one GPU; with one (the default) none of it runs. **It has not been run on multiple devices.** Verify it as described below before relying on it.

**How it works.** This is synchronous data parallelism built on Burn's automatic differentiation, not on its collective-communication code (which is available only through its `Learner`):

1. The total batch is split evenly across the devices.
2. Each step, the model is copied to every device with `to_device`, which keeps the copy inside the autodiff graph.
3. Each device computes the loss on its own shard, using data it holds itself.
4. The shard losses are moved to GPU 0 and summed, each weighted by its share of the batch, giving the mean loss over the whole batch.
5. One backward pass sends gradients back through the copies, which adds them up on GPU 0's parameters.
6. The optimiser updates only those parameters; the next step's copies see the new values.

**Settings.** `batch` is the total across devices. Raise `lr` with it, as in 12.4. Devices are CUDA indices `0..N` or the first `N` discrete GPUs for wgpu; with `gpus=1` Burn's default device is used, so `BURN_DEVICE` still works.

**Costs.** The model is re-copied each step and the loss and gradients cross between devices, which is cheap for a small network but not free. Evaluation and probes run on GPU 0 only. Each device holds its own copy of the data or pool (12.4), so memory per device does not shrink. For the small default network, two GPUs may give little or no speed-up; the benefit appears with a larger network or batch.

**Verify it.**

1. At step 1 the log prints `gradients reached N parameter tensors`. N must be the same for `gpus=1` and `gpus=2`. If it is not, or if training stops with `no gradients reached the model parameters`, gradients are not flowing back through the device copies on your Burn build, and multi-GPU training will not work as written.
2. Train a few hundred steps with `gpus=1` and with `gpus=2` (same seed, same total batch). The loss curves should look similar. They will not be identical, because the batches are composed differently.

**Not implemented.** All-reduce through Burn's DDP or collective operations, multi-node training, and heterogeneous devices.

### 12.9 Not implemented

- **True mixed precision** with float32 master weights (12.6).
- **Overlapping pool swaps with computation** when streaming (12.7).
- **A GPU simulator** (12.2).
- **Gradient clipping.**
- **Benchmark numbers.** None have been collected. Use the `episodes/s`, `M events/s` and `samples/s` figures the tools print to find where the time goes on your machine before optimising further.

---

## 13. Troubleshooting

### Compile errors from Burn

Burn 0.22 changed its API substantially (no backend type parameter; the `Device` carries the backend). The `lob-ml` code was written from the documentation and the places most likely to need a one-line fix are:

| Symptom | Likely fix |
|---|---|
| `no method named step` on the optimizer | Add `use burn::optim::Optimizer;` in `train.rs` and `masked.rs`. |
| `from_data` or `TensorData::new` signature errors | Adjust in `model.rs` (`f32_tensor`) and `train.rs` (`int_tensor`); all construction is in those two helpers. |
| `into_data().to_vec` not found | Adjust `to_vec` in `model.rs`; it is the only place that reads tensors back. |
| `CrossEntropyLoss::new` arguments differ | Adjust in `train.rs` (one call). |
| Checkpoint save/load errors | `BurnpackStore` usage in `train.rs` and `masked.rs`. |
| Unknown Burn or `burn-store` feature | Edit the dependency lines in `lob-ml/Cargo.toml`. |
| `configure`, `supports_dtype`, `cast` or `expand` signatures | Precision is in `precision.rs` and `model.rs` (`to_vec`); the mask `expand` is in `masked.rs`. |
| `to_device` on the model or the loss | The multi-GPU copy is in `engine.rs` (`parallel_loss`). |
| `Device::cuda(i)` or `DeviceKind::DiscreteGpu(i)` index type | The device list is in `engine.rs` (`gpu_devices`); adjust the integer type. |
| `with_epsilon` not found | Optimiser settings are in `train.rs` (`adam`). |

All Burn calls are confined to `model.rs`, `train.rs` and `masked.rs`; the data pipeline does not depend on them.

### Runtime messages

| Message | Meaning and fix |
|---|---|
| `INTEGRITY PROBLEM: see report.md` | The event logs are inconsistent. Run `just test`; if `logs_replay_cleanly` fails, the generator or `lob-core` change in Section 2 is wrong. Do not train. |
| `need at least 4 usable episodes` | Too few healthy episodes. Generate more, or check why they are flagged. |
| `a split has no valid samples` | Episodes are too short for the window and horizon. Raise `duration`, lower `window` or `horizon`. |
| `--holdout X needs episodes of that model plus at least 3 of other models` | Generate with `gen_model=all` and more episodes. |
| `no evaluation ran` | `eval_every` exceeds `steps`. Lower it. |
| Many `FLAGGED` episodes | The parameter draw is too wild (`randomize=full`) or a model's defaults are degenerate. Lower the jitter or inspect the flagged reasons in `data/run.json`. |
| `profile fast is not defined` | Add the `[profile.fast]` block from Section 12 to the root `Cargo.toml`, or use `profile=release`. |
| GPU out-of-memory while uploading data | Training and evaluation each keep a full copy of the features on the device. Use fewer episodes (`--max-episodes`), or `latent_hz=5` when generating (Section 12). |
| `this device cannot compute in bf16` | Half precision needs a GPU build. Use `precision=f32`, or build with `gpu_backend=cuda` or `wgpu` (Section 12.6). |
| `the loss became NaN` | In f16, raise stability: lower `lr`, try `loss_scale=128`, or use `bf16`. In any precision, lower `lr` and check the data. |
| `--batch N is smaller than --gpus M` | Make the total batch at least the number of GPUs. |
| `no gradients reached the model parameters` | Multi-GPU gradients are not flowing through the device copies (Section 12.8). Use `gpus=1`. |
| `--no-cache cannot be combined with ...` | Streaming and `eval_episodes` read features from the cache; remove `--no-cache`. |
| `NaN` loss | Lower the learning rate (run directly with `--lr 3e-4`) and check that `just report` shows healthy data. |

### Slow training or high memory

- Use fewer or shorter episodes (`--max-episodes`).
- Reduce `--batch` or `--channels`.
- Use a GPU build and a bigger batch (Section 12).

---

## 14. Limitations

State these when you interpret results:

- **No real data.** Realism is measured against heuristic reference ranges, not against a real market. Calibration and a real-data comparison are a later stage.
- **Transfer is tested only across the four simulators.** A model that transfers across them may still not transfer to real markets.
- **Direction labels depend on the horizon and threshold.** The flat band is set from training data so about a third of moves are flat; different thresholds give different tasks.
- **Frozen linear probes only.** Fine-tuning a pretrained encoder end to end is not implemented yet.
- **Half precision is pure reduced precision**, not mixed precision with float32 master weights (Section 12.6).
- **Multi-GPU training has not been run on multiple devices** (Section 12.8). Streaming and half precision have not been run on a GPU either.
- **Features are a fixed hand-made L2 snapshot plus flow counts.** The L3 log contains more (order ids, queue positions) than the features use.
- **Not yet simulated:** hidden liquidity, latency, queue-position cancellations, meta-order execution. The simulator cannot yet teach a model about them.
- **Intraday seasonality is not checked** by the report because episodes are shorter than one session cycle.
- **Unverified build.** See Section 13.

---

## 15. Command cheat sheet

| Goal | Command |
|---|---|
| Compile everything | `just check` |
| Run all tests | `just test` |
| End-to-end sanity run | `just smoke` |
| Generate data | `just gen` |
| Generate from a scenario | `just gen-preset "Flash crash"` |
| Quality report | `just report` then `just report-show` |
| Supervised baseline | `just train-supervised` |
| Self-supervised pretraining | `just train-masked` |
| Hold one model out | `just train-holdout hawkes [supervised]` |
| Hold each model out | `just holdout-all [supervised]` |
| Re-run evaluation on a saved run | `just probe masked` |
| Print a run's metrics | `just metrics masked` |
| Generate, check, train both | `just pipeline` |
| Delete data and runs | `just clean-ml` |
| Override settings | `just episodes=200 horizon=50 data=data-big gen` |
| GPU training | `LOB_ML_FLAGS="--features wgpu" just batch=512 lr=2e-3 train-masked` |
| Fastest CPU code (needs `[profile.fast]`) | `just profile=fast gen` |
| Pre-build the feature cache | `just cache-features` |
| Hold out all four models, run concurrently | `just holdout-all-parallel [supervised]` |
| GPU training recipe | `just gpu_backend=cuda precision=bf16 batch=512 lr=2e-3 train-gpu` |
| Two GPUs | `just gpu_backend=cuda gpus=2 batch=1024 train-gpu` |
| Data that does not fit in memory | `just gpu_backend=cuda pool=200 train-gpu` |

Typical full session:

```
just check && just test       # once
just smoke                    # once
just gen
just report-show              # read it before going on
just train-supervised
just train-masked
just holdout-all
just holdout-all supervised
```

---

## 16. Appendix: formats and definitions

### A. Episode files

**`events.bin`** is an array of 32-byte little-endian records.

| Field | Type | Meaning |
|---|---|---|
| `t_us` | u64 | Simulated time in microseconds. |
| `id` | u32 | Order id (the taker's id for a trade). Unique within an episode. |
| `aux` | u32 | For a trade: the maker's order id. Otherwise 0. |
| `price` | u32 | Price in ticks. |
| `qty` | u32 | Quantity (see the table below). |
| `kind` | u8 | 0 = ADD, 1 = CANCEL, 2 = TRADE. |
| `side` | u8 | 0 = bid, 1 = ask. For a trade, the taker's side. |
| padding | 6 bytes | |

| kind | id | aux | side | price | qty |
|---|---|---|---|---|---|
| ADD | the order | 0 | order side | limit price | resting quantity |
| CANCEL | the order | 0 | order side | resting price | quantity removed |
| TRADE | taker | maker | taker side | trade price | quantity filled |

A market order produces only TRADE records. A limit order that crosses produces TRADEs, then an ADD for any remainder. `lob_data::BookReplay` rebuilds the book from these records and flags any inconsistency.

**`latents.bin`** is rows of `f64`, one row per grid step: the time in seconds, then the columns named in `manifest.latent_names`. Columns beginning `obs_` (`obs_mid`, `obs_spread`, `obs_imbalance5`) are observations of the book (NaN while a side is empty). The rest are the model's hidden state and are never fed to a model as input.

**`manifest.json`** records the model, the full parameter set, the seed, generator version, counts, warm-up and duration, the latent column names, and the health verdict.

### B. The 47 features per step

| Index | Feature |
|---|---|
| 0 to 19 | Bid levels 1 to 10: price offset below mid (in tens of ticks) and log quantity, interleaved |
| 20 to 39 | Ask levels 1 to 10: same, above mid |
| 40 | Spread |
| 41 | Order-book imbalance over the top 5 levels |
| 42 | Signed trade volume in the step (log-scaled; buys positive) |
| 43 | Number of trades in the step (log-scaled) |
| 44 | Number of adds in the step (log-scaled) |
| 45 | Number of cancels in the step (log-scaled) |
| 46 | Change in mid price since the previous step |

All features are then standardised with the training-set mean and standard deviation. A missing level (fewer than 10 populated) is zero.

### C. Labels

For a sample ending at step `t`, the move is `mid[t + horizon] - mid[t]` in ticks. With a threshold `θ` fitted on the training data so that `flat_frac` (34%) of moves are flat:

- down if the move is below `-θ`;
- up if the move is above `+θ`;
- flat otherwise.

A sample is valid only if the step is after the warm-up, a full window lies behind it, and both mid prices exist (neither side of the book was empty).

### D. Repository layout added by the pipeline

```
lob-data/      episode format, writer, reader, book replay
lob-gen/       headless generator
lob-report/    quality report
lob-ml/        features, feature cache, device-resident data, training, probes
docs/TRAINING.md   this guide
data/          generated episodes          (not committed)
runs/          trained models and metrics  (not committed)
```
