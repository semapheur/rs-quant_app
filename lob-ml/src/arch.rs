//! Architecture specs: what the encoder is made of, chosen at run time.
//!
//! An `ArchSpec` is a stem, a list of layers and a pooling rule. It comes from a built-in preset
//! (`--arch mamba3`) or a TOML / JSON file (`--arch configs/my.toml`), and is stored in `run.json`.
//!
//! Layers (see docs/references.bib):
//!   conv       Conv1d + ReLU                                         (zhang_etal_2019, DeepLOB)
//!   attention  temporal self-attention, pre-norm                     (article_wallbridge_2020, article_xiao_etal_2025)
//!   feature    attention ACROSS channels (feature axis)              (article_berti_kasneci_2025, TLOB)
//!   bin        bilinear normalisation over time and features         (TLOB)
//!   mamba      selective SSM, sequential scan (Mamba-1)              (article_gu_dao_2024)
//!   mamba2     SSD: scalar-decay SSM in its dual (matmul) form       (article_dao_gu_2024)
//!   mamba3     exp-trapezoidal + complex (RoPE) + optional MIMO      (article_lahoti_2026)
//!   swiglu     gated MLP, the block Mamba-3 alternates with
//! Bidirectional variants (article_zhu_2024) suit the masked objective.

use serde::{Deserialize, Serialize};
use std::path::Path;

fn one() -> usize {
  1
}
fn k5() -> usize {
  5
}
fn heads() -> usize {
  4
}
fn ff() -> usize {
  2
}
fn d_state() -> usize {
  16
}
fn expand() -> usize {
  2
}
fn d_conv() -> usize {
  4
}
fn yes() -> bool {
  true
}
fn feat_dim() -> usize {
  32
}
fn chunk() -> usize {
  64
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum LayerSpec {
  Conv {
    #[serde(default = "k5")]
    kernel: usize,
    #[serde(default = "one")]
    repeat: usize,
  },
  /// self-attention over time steps (tokens = steps)
  Attention {
    #[serde(default = "heads")]
    heads: usize,
    #[serde(default = "ff")]
    ff_mult: usize,
    #[serde(default = "one")]
    repeat: usize,
  },
  /// self-attention over channels (tokens = channels, each token is its whole time series).
  /// Needs the fixed window length. `dim` is the attention width and must be divisible by `heads`.
  Feature {
    #[serde(default = "heads")]
    heads: usize,
    #[serde(default = "feat_dim")]
    dim: usize,
    #[serde(default = "ff")]
    ff_mult: usize,
    #[serde(default = "one")]
    repeat: usize,
  },
  /// bilinear normalisation (per-channel over time, per-step over channels, learned mix)
  Bin {},
  Mamba {
    #[serde(default = "d_state")]
    d_state: usize,
    #[serde(default = "expand")]
    expand: usize,
    #[serde(default = "d_conv")]
    d_conv: usize,
    #[serde(default)]
    bidirectional: bool,
    #[serde(default = "one")]
    repeat: usize,
  },
  /// Mamba-2: heads of scalar-decay SSMs, B/C shared across heads, causal conv, gated norm
  Mamba2 {
    #[serde(default = "heads")]
    heads: usize,
    #[serde(default = "d_state")]
    d_state: usize,
    #[serde(default = "expand")]
    expand: usize,
    #[serde(default = "d_conv")]
    d_conv: usize,
    /// steps per chunk of the scan; 0 = no chunking (quadratic in the window)
    #[serde(default = "chunk")]
    chunk: usize,
    #[serde(default)]
    bidirectional: bool,
    #[serde(default = "one")]
    repeat: usize,
  },
  /// Mamba-3: data-dependent A, BC-norm + bias, optional exp-trapezoidal rule, complex state
  /// (data-dependent RoPE), MIMO of the given rank; no short conv unless asked for.
  Mamba3 {
    #[serde(default = "heads")]
    heads: usize,
    /// must be even when `rope` is on (complex pairs)
    #[serde(default = "d_state")]
    d_state: usize,
    #[serde(default = "expand")]
    expand: usize,
    /// MIMO rank; 1 = SISO
    #[serde(default = "one")]
    rank: usize,
    #[serde(default = "yes")]
    trapezoid: bool,
    #[serde(default = "yes")]
    rope: bool,
    #[serde(default)]
    conv: bool,
    #[serde(default = "d_conv")]
    d_conv: usize,
    #[serde(default = "chunk")]
    chunk: usize,
    #[serde(default)]
    bidirectional: bool,
    #[serde(default = "one")]
    repeat: usize,
  },
  Swiglu {
    #[serde(default = "ff")]
    ff_mult: usize,
    #[serde(default = "one")]
    repeat: usize,
  },
}

impl LayerSpec {
  pub fn repeat(&self) -> usize {
    match self {
      Self::Conv { repeat, .. }
      | Self::Attention { repeat, .. }
      | Self::Feature { repeat, .. }
      | Self::Mamba { repeat, .. }
      | Self::Mamba2 { repeat, .. }
      | Self::Mamba3 { repeat, .. }
      | Self::Swiglu { repeat, .. } => *repeat,
      Self::Bin {} => 1,
    }
  }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Pool {
  #[default]
  MeanMax,
  Mean,
  Last,
}

impl std::str::FromStr for Pool {
  type Err = String;
  fn from_str(s: &str) -> Result<Self, String> {
    match s {
      "mean_max" | "meanmax" => Ok(Self::MeanMax),
      "mean" => Ok(Self::Mean),
      "last" => Ok(Self::Last),
      _ => Err(format!("unknown pool '{s}' (mean_max, mean or last)")),
    }
  }
}

impl Pool {
  pub fn code(self) -> usize {
    match self {
      Self::MeanMax => 0,
      Self::Mean => 1,
      Self::Last => 2,
    }
  }
}

/// `conv` projects features (+ mask channel) to `channels`. `identity` skips the projection, so
/// the blocks see the raw standardised features (width = features + 1): what TLOB does, and the
/// only way a feature-axis layer attends over real, named features.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Stem {
  #[default]
  Conv,
  Identity,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ArchSpec {
  #[serde(default = "default_name")]
  pub name: String,
  #[serde(default)]
  pub channels: Option<usize>,
  #[serde(default)]
  pub embed: Option<usize>,
  #[serde(default)]
  pub stem: Stem,
  #[serde(default = "one")]
  pub stem_kernel: usize,
  #[serde(default)]
  pub pool: Pool,
  pub layers: Vec<LayerSpec>,
}

fn default_name() -> String {
  "custom".into()
}

impl Default for ArchSpec {
  fn default() -> Self {
    preset("cnn").unwrap()
  }
}

pub const PRESETS: [&str; 12] = [
  "cnn",
  "transformer",
  "tlob",
  "mamba",
  "bimamba",
  "hybrid",
  "mamba2",
  "mamba3",
  "mamba3-mimo",
  "bimamba3",
  "mamba-last",
  "mamba3-last",
];

fn mamba3(rank: usize, bidirectional: bool) -> Vec<LayerSpec> {
  // Mamba-3 layout: alternate the SSM block with a SwiGLU block
  (0..3)
    .flat_map(|_| {
      [
        LayerSpec::Mamba3 {
          heads: 4,
          d_state: 16,
          expand: 2,
          rank,
          trapezoid: true,
          rope: true,
          conv: false,
          d_conv: 4,
          chunk: 64,
          bidirectional,
          repeat: 1,
        },
        LayerSpec::Swiglu {
          ff_mult: 2,
          repeat: 1,
        },
      ]
    })
    .collect()
}

pub fn preset(name: &str) -> Option<ArchSpec> {
  let mamba = |bidirectional, repeat| LayerSpec::Mamba {
    d_state: 16,
    expand: 2,
    d_conv: 4,
    bidirectional,
    repeat,
  };
  let attn = |repeat| LayerSpec::Attention {
    heads: 4,
    ff_mult: 2,
    repeat,
  };
  let mut stem = Stem::Conv;
  let mut pool = Pool::MeanMax;
  let (stem_kernel, layers) = match name {
    "cnn" => (
      5,
      vec![
        LayerSpec::Conv {
          kernel: 5,
          repeat: 1,
        },
        LayerSpec::Conv {
          kernel: 3,
          repeat: 1,
        },
      ],
    ),
    "transformer" => (1, vec![attn(4)]),
    // TLOB: BiN, then alternating temporal and feature attention on the raw features
    "tlob" => {
      stem = Stem::Identity;
      (
        1,
        vec![
          LayerSpec::Bin {},
          attn(1),
          LayerSpec::Feature {
            heads: 4,
            dim: 32,
            ff_mult: 2,
            repeat: 1,
          },
          attn(1),
          LayerSpec::Feature {
            heads: 4,
            dim: 32,
            ff_mult: 2,
            repeat: 1,
          },
        ],
      )
    }
    "mamba" => (1, vec![mamba(false, 4)]),
    "bimamba" => (1, vec![mamba(true, 4)]),
    "hybrid" => (1, vec![mamba(false, 2), attn(1), mamba(false, 2), attn(1)]),
    "mamba2" => (
      1,
      (0..4)
        .map(|_| LayerSpec::Mamba2 {
          heads: 4,
          d_state: 16,
          expand: 2,
          d_conv: 4,
          chunk: 64,
          bidirectional: false,
          repeat: 1,
        })
        .collect(),
    ),
    "mamba3" => (1, mamba3(1, false)),
    "mamba3-mimo" => (1, mamba3(4, false)),
    // causal models read the state at the newest step
    "mamba-last" => {
      pool = Pool::Last;
      (1, vec![mamba(false, 4)])
    }
    "mamba3-last" => {
      pool = Pool::Last;
      (1, mamba3(1, false))
    }
    "bimamba3" => (1, mamba3(1, true)),
    _ => return None,
  };
  Some(ArchSpec {
    name: name.into(),
    channels: None,
    embed: None,
    stem,
    stem_kernel,
    pool,
    layers,
  })
}

impl ArchSpec {
  /// Width of the tensors the blocks see.
  pub fn width(&self, channels: usize, features: usize) -> usize {
    if self.stem == Stem::Identity {
      features + 1
    } else {
      channels
    }
  }

  /// `width` from `width()`, `window` = steps per sample.
  pub fn validate(&self, width: usize, window: usize) -> Result<(), String> {
    if self.layers.is_empty() {
      return Err("architecture has no layers".into());
    }
    if self.stem_kernel == 0 {
      return Err("stem_kernel must be at least 1".into());
    }
    for (i, l) in self.layers.iter().enumerate() {
      let bad = |m: String| Err(format!("layer {i}: {m}"));
      if l.repeat() == 0 {
        return bad("repeat must be at least 1".into());
      }
      match l {
        LayerSpec::Attention { ff_mult, .. } | LayerSpec::Feature { ff_mult, .. }
          if *ff_mult == 0 =>
        {
          return bad("ff_mult must be at least 1".into())
        }
        LayerSpec::Conv { kernel, .. } if *kernel == 0 => {
          return bad("kernel must be at least 1".into())
        }
        LayerSpec::Attention { heads, .. } if *heads == 0 || width % heads != 0 => {
          return bad(format!("heads ({heads}) must divide the width ({width})"))
        }
        LayerSpec::Feature { heads, dim, .. } => {
          if window < 2 {
            return bad("feature attention needs --window of at least 2".into());
          }
          if *heads == 0 || *dim == 0 || dim % heads != 0 {
            return bad(format!("heads ({heads}) must divide dim ({dim})"));
          }
        }
        LayerSpec::Bin {} if window < 2 => return bad("bin needs --window of at least 2".into()),
        LayerSpec::Mamba {
          d_state,
          expand,
          d_conv,
          ..
        } if *d_state == 0 || *expand == 0 || *d_conv == 0 => {
          return bad("d_state, expand and d_conv must be at least 1".into())
        }
        LayerSpec::Mamba2 {
          heads,
          d_state,
          expand,
          d_conv,
          ..
        } => {
          if window < 2 {
            return bad("mamba2 needs --window of at least 2".into());
          }
          if *d_state == 0
            || *d_conv == 0
            || *expand == 0
            || *heads == 0
            || (expand * width) % heads != 0
          {
            return bad(format!(
              "heads ({heads}) must divide expand * width ({})",
              expand * width
            ));
          }
        }
        LayerSpec::Mamba3 {
          heads,
          d_state,
          expand,
          rank,
          rope,
          d_conv,
          ..
        } => {
          if window < 2 {
            return bad("mamba3 needs --window of at least 2".into());
          }
          if *d_state == 0
            || *rank == 0
            || *d_conv == 0
            || *expand == 0
            || *heads == 0
            || (expand * width) % heads != 0
          {
            return bad(format!(
              "heads ({heads}) must divide expand * width ({}); rank, d_state >= 1",
              expand * width
            ));
          }
          if *rope && d_state % 2 != 0 {
            return bad("d_state must be even with rope = true".into());
          }
        }
        LayerSpec::Swiglu { ff_mult, .. } if *ff_mult == 0 => {
          return bad("ff_mult must be at least 1".into())
        }
        _ => {}
      }
    }
    Ok(())
  }

  /// Layers an event model may use: causal ones only.
  pub fn validate_causal(&self) -> Result<(), String> {
    for (i, l) in self.layers.iter().enumerate() {
      match l {
          LayerSpec::Mamba2 { bidirectional: false, .. }
          | LayerSpec::Mamba3 { bidirectional: false, .. }
          | LayerSpec::Swiglu { .. } => {}
          other => {
            return Err(format!(
              "layer {i}: {other:?} is not causal; an event model allows mamba2 / mamba3 (bidirectional = false) and swiglu"
            ))
          }
        }
    }
    Ok(())
  }

  pub fn has_attention(&self) -> bool {
    self
      .layers
      .iter()
      .any(|l| matches!(l, LayerSpec::Attention { .. }))
  }
}

pub fn resolve(arg: &str) -> Result<ArchSpec, String> {
  if let Some(p) = preset(arg) {
    return Ok(p);
  }
  let path = Path::new(arg);
  if !path.exists() {
    return Err(format!(
      "'{arg}' is neither a preset ({}) nor an existing file",
      PRESETS.join(", ")
    ));
  }
  let text = std::fs::read_to_string(path).map_err(|e| format!("{arg}: {e}"))?;
  let mut spec: ArchSpec = if arg.ends_with(".json") {
    serde_json::from_str(&text).map_err(|e| format!("{arg}: {e}"))?
  } else {
    toml::from_str(&text).map_err(|e| format!("{arg}: {e}"))?
  };
  if spec.name == "custom" {
    if let Some(stem) = path.file_stem() {
      spec.name = stem.to_string_lossy().into_owned();
    }
  }
  Ok(spec)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn presets_validate_and_round_trip() {
    use crate::features::N_FEATURES;
    for name in PRESETS {
      let p = preset(name).unwrap();
      p.validate(p.width(64, N_FEATURES), 50).unwrap();
      let back: ArchSpec = toml::from_str(&toml::to_string_pretty(&p).unwrap()).unwrap();
      assert_eq!(back, p, "{name}");
    }
  }

  #[test]
  fn file_with_defaults_parses() {
    let s: ArchSpec = toml::from_str(
      "name = \"x\"\n[[layers]]\ntype = \"mamba3\"\nrank = 2\n[[layers]]\ntype = \"bin\"\n[[layers]]\ntype = \"attention\"\n",
    ).unwrap();
    assert_eq!(s.layers.len(), 3);
    assert!(s.validate(64, 50).is_ok());
    assert!(s.validate(30, 50).is_err()); // 4 heads do not divide 30
  }
}
