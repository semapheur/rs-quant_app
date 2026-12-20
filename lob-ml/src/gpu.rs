//! Device-resident training data.
//!
//! Building every batch on the host (index, normalise, copy) and uploading it each step
//! leaves a GPU idle waiting on the CPU. Instead, ALL normalised feature rows of ALL
//! episodes are uploaded once as one [total_steps, features] tensor. A batch is then
//! gathered on the device from a short list of row indices, so the per-step host work is
//! only choosing the indices. Nothing about the model or the results changes.
//!
//! Memory: total_steps * N_FEATURES(63) * bytes-per-float (about 0.9 MB per 360-second episode in f32,
//! half that in bf16 or f16). Training needs one copy on each autodiff device and evaluation
//! another on the plain device. Only the episodes you pass to `upload` are uploaded, which is
//! how streaming keeps device memory bounded.

use crate::dataset::{Dataset, Norm, Sample};
use crate::features::N_FEATURES;
use crate::model::f32_tensor;
use burn::tensor::{Device, Int, Tensor, TensorData};

/// Samples per evaluation batch (inference needs no gradients, so batches can be large).
pub const EVAL_BATCH: usize = 1024;

pub struct DeviceData {
  feats: Tensor<2>,
  /// first row of each episode inside `feats` (usize::MAX for episodes that were not uploaded)
  base: Vec<usize>,
  window: usize,
}

impl DeviceData {
  /// Upload the (already loaded) features of the episodes in `ids`.
  pub fn upload(ds: &Dataset, norm: &Norm, device: &Device, ids: &[usize]) -> Self {
    let total: usize = ids.iter().map(|&i| ds.eps[i].steps).sum();
    let mut data = Vec::with_capacity(total * N_FEATURES);
    let mut base = vec![usize::MAX; ds.eps.len()];
    let mut offset = 0;
    for &i in ids {
      let e = &ds.eps[i];
      assert_eq!(
        e.feats.len(),
        e.steps * N_FEATURES,
        "features of {} are not loaded",
        e.name
      );
      base[i] = offset;
      for row in e.feats.chunks_exact(N_FEATURES) {
        data.extend((0..N_FEATURES).map(|f| (row[f] - norm.mean[f]) / norm.std[f]));
      }
      offset += e.steps;
    }
    Self {
      feats: f32_tensor(data, [total.max(1), N_FEATURES], device),
      base,
      window: ds.window,
    }
  }

  /// Inputs for a batch, [batch, feature, time] (what Conv1d expects), gathered on the device.
  pub fn x(&self, samples: &[Sample], device: &Device) -> Tensor<3> {
    let (b, t_len) = (samples.len(), self.window);
    let mut idx = Vec::with_capacity(b * t_len);
    for s in samples {
      let base = self.base[s.ep as usize];
      assert!(
        base != usize::MAX,
        "episode {} was not uploaded to this device",
        s.ep
      );
      let first = base + s.t as usize + 1 - t_len;
      idx.extend((first..first + t_len).map(|r| r as i64));
    }
    let n = idx.len();
    let ids = Tensor::<1, Int>::from_data(TensorData::new(idx, [n]), device);
    self
      .feats
      .clone()
      .select(0, ids)
      .reshape([b, t_len, N_FEATURES])
      .swap_dims(1, 2)
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::features::EpisodeData;
  use crate::model::to_vec;
  use lob_proto::ModelKind;

  /// The device gather must produce exactly what the (slow) host path produces.
  #[test]
  fn device_batches_match_host_batches() {
    let mk = |seed: usize, steps: usize| EpisodeData {
      name: format!("e{seed}"),
      kind: ModelKind::Stylized,
      steps,
      warmup_steps: 0,
      feats: (0..steps * N_FEATURES)
        .map(|i| ((i * 31 + seed * 7) % 97) as f32)
        .collect(),
      mid: vec![100.0; steps],
      hidden_names: vec![],
      hidden: vec![],
    };
    let ds = Dataset::new(vec![mk(1, 30), mk(2, 40)], 6, 2);
    let norm = ds.fit_norm(&[0, 1]);
    let device = Device::default();
    let data = DeviceData::upload(&ds, &norm, &device, &[0, 1]);

    let samples = [
      Sample { ep: 0, t: 10 },
      Sample { ep: 1, t: 39 },
      Sample { ep: 1, t: 5 },
    ];
    let on_device = to_vec(data.x(&samples, &device));
    let on_host = ds.x_batch(&samples, &norm);
    assert_eq!(on_device.len(), on_host.len());
    for (a, b) in on_device.iter().zip(&on_host) {
      assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
  }
}
