use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum JobSpec {
  Train {
    data: String,
    run: String,
    objective: String,
    arch: String,
    steps: u32,
    batch: u32,
    lr: f64,
    window: u32,
    horizon: u32,
    seed: u64,
  },
  /// Re-run the frozen-representation probes on a saved run
  Probe { data: String, run: String },
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub enum JobState {
  #[default]
  Idle,
  Running,
  Done,
  Failed(String),
  Stopped,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct JobStatus {
  pub state: JobState,
  pub step: u32,
  pub steps: u32,
  /// (step, training loss)
  pub losses: Vec<(u32, f64)>,
  /// last output lines
  pub log: Vec<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct RunSummary {
  pub name: String,
  pub objective: String,
  pub arch: String,
  pub accuracy: Option<f64>,
  pub ic: Option<f64>,
  /// masked, JEPA or bits/event, depending on the objective
  pub test_loss: Option<f64>,
  pub probe_gain: Option<f64>,
}
