build-ml:
  cargo build --release -p lob-ml ${LOB_ML_FLAGS:-}

dev-server: build-ml
  cargo watch -x 'run --release -p server'

dev-ui:
  dx serve -p ui --platform web

check:
  cargo check --workspace --exclude ui
  cargo check -p ui --target wasm32-unknown-unknown

build:
  RUSTFLAGS="-C target-cpu=native" cargo build --release -p server
  cd ui && dx build --release
  rm -rf public && cp -r target/dx/ui/release/web/public public

# ---------------------------------------------------------------------------
# Synthetic data and machine learning pipeline. Full walkthrough: docs/training.md
#
# Every setting below can be overridden per call, before the recipe name:
#   just episodes=200 duration=600 gen
#   just data=data-big runs=runs-big report train-masked
#   just arch=mamba3 pool_mode=last aux=50,100 train-supervised
#   just ablate=flow,relative,order train-supervised          (switch feature groups off)
#   just cost_ticks=1.0 aux=30,50 train-supervised      (print the tick edge net of a cost)
# Walk-forward (episodes in name order are time; each fold trains on the past):
#   just wf=5 wf_embargo=3 train-supervised             (-> {{runs}}/supervised/fold-0 .. fold-4)
#   just wf=5 train-masked && just wf=5 train-finetune  (pretrain and fine-tune per fold)
#   just wf=5 wf_fold=4 train-supervised                (only the newest fold)
#   just probe supervised/fold-2                        (re-probe one fold)
# Seed noise (mean and spread over seeds; the split stays fixed):
#   just seeds=1,2,3,4,5 seeds-run
#   just wf=5 wf_fold=4 seeds=1,2,3,4,5 seeds-run       (seed noise on the newest fold)
# To train on a GPU build (needs the wgpu or cuda feature), with a GPU-sized batch:
#   LOB_ML_FLAGS="--features wgpu" just batch=512 lr=2e-3 train-masked
#   just gpu_backend=cuda precision=bf16 batch=512 lr=2e-3 train-gpu       (same, in one recipe)
#   just gpu_backend=cuda gpus=2 batch=1024 train-gpu                       (two GPUs, batch split between them)
#   just gpu_backend=cuda pool=200 eval_episodes=32 train-gpu               (stream: 200 episodes in memory at a time)
# For the fastest CPU code (longer compile): just profile=fast gen
# ---------------------------------------------------------------------------

set positional-arguments

arch := "cnn"
data := "data"
runs := "runs"
profile := "release"
episodes := "64"
duration := "300"
warmup := "60"
seed := "1"
randomize := "jitter:0.3"
gen_model := "all"
latent_hz := "10"
interval := "1s"
window := "50"
horizon := "10"
steps := "2000"
batch := "64"
lr := "1e-3"
precision := "f32"
loss_scale := "1"
gpus := "1"
pool := "0"
pool_steps := "200"
eval_episodes := "0"
gpu_backend := "wgpu"
# extra regression horizons, e.g. 50,100 (empty = only --horizon)
aux := ""
# feature groups to switch off, comma-separated: flow, relative, order (empty = none)
ablate := ""
# override the architecture's pooling: mean_max, mean or last (empty = the architecture's own)
pool_mode := ""
# fine-tuning: steps with the pretrained encoder frozen
freeze_steps := "0"
# round-trip trading cost in ticks, to print the edge net of it (0 = gross only; the log prints the mean spread)
cost_ticks := "0"
# seed of the episode split (empty = follow seed). Fix it to measure initialisation noise alone;
# when pretraining and fine-tuning with a random split, give both runs the same value
split_seed := ""
# seeds for `just seeds-run`
seeds := "1,2,3,4,5"
# walk-forward: number of folds (0 = random split). Not combinable with the holdout recipes
wf := "0"
# episodes per test block, per validation block, and left out between train/validation and
# validation/test (0 = automatic, same as the test block, none)
wf_test := "0"
wf_val := "0"
wf_embargo := "0"
# train on at most this many of the most recent episodes (0 = everything before the fold)
wf_window := "0"
# run only this fold, counting from 0 = the oldest test block (empty = all folds, one process each)
wf_fold := ""

# Optional flags, added only when the variable is set. (An if-expression cannot be followed by
# "+" in a justfile, so each one is its own variable.)
opt_aux := if aux == "" { "" } else { " --aux-horizons " + aux }
opt_pool := if pool_mode == "" { "" } else { " --pool " + pool_mode }
opt_ablate := if ablate == "" { "" } else { " --ablate " + ablate }
opt_split := if split_seed == "" { "" } else { " --split-seed " + split_seed }
opt_wf := if wf == "0" { "" } else { " --walk-forward " + wf + " --wf-test " + wf_test + " --wf-val " + wf_val + " --wf-embargo " + wf_embargo + " --wf-train-window " + wf_window }
opt_wf_fold := if wf_fold == "" { "" } else { " --wf-fold " + wf_fold }
# `seeds-run` must hold the split fixed, or the spread would mix split and init noise
opt_seeds_split := if split_seed == "" { " --split-seed " + seed } else { "" }

# Everything except --seed, --window and --ablate. `seeds-run` sets its own seeds, and a sweep
# sets its own window or ablation.
train_base := "--horizon " + horizon + " --steps " + steps + " --batch " + batch + " --lr " + lr + " --precision " + precision + " --loss-scale " + loss_scale + " --gpus " + gpus + " --pool-episodes " + pool + " --pool-steps " + pool_steps + " --eval-episodes " + eval_episodes + " --arch " + arch + " --cost-ticks " + cost_ticks + opt_aux + opt_pool + opt_split + opt_wf + opt_wf_fold
train_common := train_base + " --seed " + seed
train_args := "--window " + window + " " + train_common + opt_ablate

# Run every unit test in the workspace (UI excluded)
test:
  cargo test --workspace --exclude ui

# Step 1: generate synthetic L3 episodes into {{data}}/ep-*
gen:
  cargo run --profile {{profile}} -p lob-gen -- --out {{data}} --model {{gen_model}} --episodes {{episodes}} --duration {{duration}} --warmup {{warmup}} --seed {{seed}} --randomize "{{randomize}}" --latent-hz {{latent_hz}}

# Step 1 variant: use one of the app's scenarios, e.g.  just gen-preset "Flash crash"
gen-preset preset:
  cargo run --profile {{profile}} -p lob-gen -- --out {{data}} --model {{gen_model}} --preset "{{preset}}" --episodes {{episodes}} --duration {{duration}} --warmup {{warmup}} --seed {{seed}} --randomize "{{randomize}}" --latent-hz {{latent_hz}}

# Step 2: dataset quality report (integrity check, stylized facts) -> {{data}}/report/
report:
  cargo run --profile {{profile}} -p lob-report -- {{data}} --interval {{interval}}

# Print the dataset card
report-show:
  cat {{data}}/report/report.md

# Featurise every episode once and cache it (later training runs skip the slow replay)
cache-features:
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- cache {{data}}

# List the architecture presets, or print one as TOML to start a custom file:  just arch-show mamba3
arch-show name="":
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- arch {{name}}

# Step 3: supervised baseline (direction + move labels) -> {{runs}}/supervised
#   with wf=N: one run per fold -> {{runs}}/supervised/fold-K
train-supervised:
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- train {{data}} --objective supervised --out {{runs}}/supervised {{train_args}}

# Step 4: self-supervised masked-step pretraining (no labels) -> {{runs}}/masked
#   with wf=N: one run per fold -> {{runs}}/masked/fold-K
train-masked:
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- train {{data}} --objective masked --out {{runs}}/masked {{train_args}}

# Step 4b: supervised fine-tuning from the masked run (same data, seed, split and settings as train-masked)
#   just freeze_steps=200 train-finetune
#   with wf=N: fold K starts from {{runs}}/masked/fold-K, so train-masked needs the same wf options
train-finetune:
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- train {{data}} --objective supervised --init-from {{runs}}/masked --freeze-steps {{freeze_steps}} --out {{runs}}/finetune {{train_args}}

# The same training with several seeds -> {{runs}}/seeds-<objective>/seed-<N>, plus summary.json
# with the mean, spread and range of each metric. The split is held fixed (split_seed, or seed
# if unset), so the spread is initialisation noise. With wf=N it needs wf_fold=K.
#   just seeds=1,2,3,4,5 seeds-run
#   just seeds=1,2,3,4,5 seeds-run masked
seeds-run objective="supervised":
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- seeds --seeds {{seeds}} --out {{runs}}/seeds-{{objective}} -- {{data}} --objective {{objective}} --window {{window}} {{train_base}}{{opt_ablate}}{{opt_seeds_split}}

# Window sweep with identical horizons; every window gets its own folder {{runs}}/w<N>/<objective>.
#   just arch=mamba3 window-sweep
#   just arch=mamba3 pool_mode=last window-sweep supervised
window-sweep objective="supervised":
  for w in 50 200 800; do cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- train {{data}} --objective {{objective}} --window $w --out {{runs}}/w$w/{{objective}} {{train_common}}{{opt_ablate}} || exit 1; done

# Feature ablations on the same split and seed -> {{runs}}/ablate-<group>/<objective>
#   (no ablation, flow off, relative off, order off, all three off)
ablate-all objective="supervised":
  for g in "" flow relative order flow,relative,order; do n=$(echo "${g:-none}" | tr , +); cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- train {{data}} --objective {{objective}} --window {{window}} --out {{runs}}/ablate-$n/{{objective}} {{train_common}} ${g:+--ablate $g} || exit 1; done

# GPU training in one recipe. Pick the backend and settings with variables, e.g.
#   just gpu_backend=cuda precision=bf16 gpus=2 batch=1024 lr=2e-3 train-gpu
#   just gpu_backend=wgpu pool=200 train-gpu supervised
train-gpu objective="masked":
  cargo run --profile {{profile}} -p lob-ml --features {{gpu_backend}} -- train {{data}} --objective {{objective}} --out {{runs}}/{{objective}}-gpu {{train_args}}

# Step 4c: JEPA pretraining (representation-space prediction) -> {{runs}}/jepa
train-jepa:
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- train {{data}} --objective jepa --out {{runs}}/jepa {{train_args}}

# Step 5: transfer test. Never train on one simulator model, test on it.
#   just train-holdout hawkes             (masked objective)
#   just train-holdout hawkes supervised
# kinds: stylized | hawkes | agents | queue-reactive
# (a different split scheme from walk-forward: leave wf at 0)
train-holdout kind objective="masked":
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- train {{data}} --objective {{objective}} --holdout {{kind}} --out {{runs}}/{{objective}}-no-{{kind}} {{train_args}}

# Step 5 for every simulator model in turn
holdout-all objective="masked":
  for k in stylized hawkes agents queue-reactive; do cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- train {{data}} --objective {{objective}} --holdout $k --out {{runs}}/{{objective}}-no-$k {{train_args}} || exit 1; done

# Step 5, all four models at once on one machine (one GPU is shared; each run keeps its own
# copy of the data on the device). Logs go to {{runs}}/logs/.
holdout-all-parallel objective="masked":
  cargo build --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-}
  mkdir -p {{runs}}/logs
  pids=""; for k in stylized hawkes agents queue-reactive; do target/{{profile}}/lob-ml train {{data}} --objective {{objective}} --holdout $k --out {{runs}}/{{objective}}-no-$k {{train_args}} > {{runs}}/logs/{{objective}}-no-$k.log 2>&1 & pids="$pids $!"; done; status=0; for p in $pids; do wait $p || status=1; done; echo "logs in {{runs}}/logs"; exit $status

# Re-run the frozen-representation evaluation on a saved run:  just probe masked
#   a walk-forward fold is a run of its own:  just probe supervised/fold-2
probe run:
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- probe {{runs}}/{{run}} {{data}}

# Print a saved run's metrics:  just metrics supervised
#   walk-forward:  just metrics supervised/fold-2   (the all-fold summary is {{runs}}/supervised/walk_forward.json)
#   seeds:         just metrics seeds-supervised/summary   is not a run; read {{runs}}/seeds-supervised/summary.json
metrics run:
  cat {{runs}}/{{run}}/metrics.json

# Whole pipeline: generate, check the data, train both objectives (stops if the data fails its integrity check)
pipeline: gen report train-supervised train-masked

# Tiny end-to-end run (a few minutes) to confirm everything works, in separate folders
smoke:
  rm -rf data-smoke runs-smoke
  just data=data-smoke runs=runs-smoke episodes=8 duration=60 warmup=20 steps=100 gen report train-supervised train-masked

# The same, but walk-forward with 2 folds (8 episodes is the smallest sensible data set for it)
smoke-wf:
  rm -rf data-smoke runs-smoke
  just data=data-smoke runs=runs-smoke episodes=8 duration=60 warmup=20 steps=100 wf=2 gen report train-supervised

# Delete generated data and trained runs (asks first)
clean-ml:
  @printf "Delete {{data}}/ and {{runs}}/ ? [y/N] "; read answer; if [ "$answer" = y ]; then rm -rf {{data}} {{runs}}; echo deleted; else echo kept; fi

# Check that the order-level tracker agrees with the book (expect 0 disagreements)
check-orders:
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- orders {{data}}

# Compare saved runs in one table (configurations averaged over seeds and folds).
#   just compare                      everything under {{runs}}
#   just compare ic                   sorted by IC (acc, ic, edge, mask, probe, latent, params, time)
#   just compare ic runs              one row per run, with the commit and data id
compare sort="" mode="":
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- compare {{runs}} {{ if sort == "" { "" } else { "--sort " + sort } }} {{ if mode == "runs" { "--per-run" } else { "" } }}

# Where does feature building spend its time? (4 episodes, best of 3)
profile-features limit="4" repeat="3":
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- profile {{data}} --limit {{limit}} --repeat {{repeat}}

# The negatives ledger:  just ledger add "title" --why "reason" --runs runs/x   |   just ledger list --search mamba
ledger *args:
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- ledger "$@"

# Tokenizer diagnostic (run before training the event model)
check-tokens:
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- tokens {{data}}

# the event model needs a causal architecture: mamba3 unless `arch` is set
event_arch := if arch == "cnn" { "mamba3" } else { arch }

train-event:
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- train {{data}} --objective event --out {{runs}}/event {{replace(train_args, "--arch " + arch + " ", "--arch " + event_arch + " ")}}

# Generate from a trained event model:  just rollout event
rollout run="event":
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- rollout {{runs}}/{{run}} {{data}}
