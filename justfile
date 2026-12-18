
dev-server:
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
# Synthetic data and machine learning pipeline. Full walkthrough: docs/TRAINING.md
#
# Every setting below can be overridden per call, before the recipe name:
#   just episodes=200 duration=600 gen
#   just data=data-big runs=runs-big report train-masked
# To train on a GPU build (needs the wgpu or cuda feature), with a GPU-sized batch:
#   LOB_ML_FLAGS="--features wgpu" just batch=512 lr=2e-3 train-masked
#   just gpu_backend=cuda precision=bf16 batch=512 lr=2e-3 train-gpu       (same, in one recipe)
#   just gpu_backend=cuda gpus=2 batch=1024 train-gpu                       (two GPUs, batch split between them)
#   just gpu_backend=cuda pool=200 eval_episodes=32 train-gpu               (stream: 200 episodes in memory at a time)
# For the fastest CPU code (longer compile): just profile=fast gen
# ---------------------------------------------------------------------------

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
train_args :=  "--window " + window + " --horizon " + horizon + " --steps " + steps + " --batch " + batch + " --lr " + lr + " --seed " + seed + " --precision " + precision + " --loss-scale " + loss_scale + " --gpus " + gpus + " --pool-episodes " + pool + " --pool-steps " + pool_steps + " --eval-episodes " + eval_episodes + " --arch " + arch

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

# Step 3: supervised baseline (direction + move labels) -> {{runs}}/supervised
train-supervised:
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- train {{data}} --objective supervised --out {{runs}}/supervised {{train_args}}

# Step 4: self-supervised masked-step pretraining (no labels) -> {{runs}}/masked
train-masked:
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- train {{data}} --objective masked --out {{runs}}/masked {{train_args}}

# GPU training in one recipe. Pick the backend and settings with variables, e.g.
#   just gpu_backend=cuda precision=bf16 gpus=2 batch=1024 lr=2e-3 train-gpu
#   just gpu_backend=wgpu pool=200 train-gpu supervised
train-gpu objective="masked":
  cargo run --profile {{profile}} -p lob-ml --features {{gpu_backend}} -- train {{data}} --objective {{objective}} --out {{runs}}/{{objective}}-gpu {{train_args}}

# Step 5: transfer test. Never train on one simulator model, test on it.
#   just train-holdout hawkes             (masked objective)
#   just train-holdout hawkes supervised
# kinds: stylized | hawkes | agents | queue-reactive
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
probe run:
  cargo run --profile {{profile}} -p lob-ml ${LOB_ML_FLAGS:-} -- probe {{runs}}/{{run}} {{data}}

# Print a saved run's metrics:  just metrics supervised
metrics run:
  cat {{runs}}/{{run}}/metrics.json

# Whole pipeline: generate, check the data, train both objectives (stops if the data fails its integrity check)
pipeline: gen report train-supervised train-masked

# Tiny end-to-end run (a few minutes) to confirm everything works, in separate folders
smoke:
  just data=data-smoke runs=runs-smoke episodes=8 duration=60 warmup=20 steps=100 gen report train-supervised train-masked

# Delete generated data and trained runs (asks first)
clean-ml:
  @printf "Delete {{data}}/ and {{runs}}/ ? [y/N] "; read answer; if [ "$answer" = y ]; then rm -rf {{data}} {{runs}}; echo deleted; else echo kept; fi
