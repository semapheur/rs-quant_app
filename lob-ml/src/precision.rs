//! Reduced-precision training.
//!
//! Burn 0.22 has no automatic mixed precision. What it does have is a per-device default
//! float dtype: configure a device before creating any tensor on it and every tensor, every
//! parameter and every optimiser state on it is that dtype. So this is reduced-precision
//! training, not classic AMP with float32 master weights:
//!
//!   * bf16 keeps float32's range but only 8 bits of precision. Recommended: no loss scaling.
//!   * f16 has more precision but a tiny range, so gradients can underflow or overflow.
//!     Experimental; use `--loss-scale` and watch for NaN.
//!
//! Both halve device memory for the data and speed up GPUs with fast half-precision units.
//! Small weight updates can be lost to rounding, so always compare against an f32 run with
//! the same settings before trusting a half-precision result.

use burn::tensor::{Device, FloatDType, IntDType};
use serde::{Deserialize, Serialize};
use std::str::FromStr;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
  #[default]
  F32,
  Bf16,
  F16,
}

impl FromStr for Precision {
  type Err = String;
  fn from_str(s: &str) -> Result<Self, String> {
    match s.to_lowercase().as_str() {
      "f32" | "fp32" => Ok(Self::F32),
      "bf16" => Ok(Self::Bf16),
      "f16" | "fp16" => Ok(Self::F16),
      _ => Err(format!("unknown precision '{s}': use f32, bf16 or f16")),
    }
  }
}

impl Precision {
  pub fn name(self) -> &'static str {
    match self {
      Self::F32 => "f32",
      Self::Bf16 => "bf16",
      Self::F16 => "f16",
    }
  }

  fn float_dtype(self) -> Option<FloatDType> {
    match self {
      Self::F32 => None,
      Self::Bf16 => Some(FloatDType::BF16),
      Self::F16 => Some(FloatDType::F16),
    }
  }
}

/// Set the device's default dtypes. Must run before ANY tensor is created on the device,
/// and only once per process. Fails clearly if the hardware cannot compute in the type.
pub fn configure(device: &mut Device, p: Precision) -> Result<(), String> {
  let Some(dtype) = p.float_dtype() else {
    return Ok(());
  };
  if !device.supports_dtype(dtype) {
    return Err(format!(
      "this device cannot compute in {}: use a GPU build (see docs/training.md, Performance and GPU) or --precision f32",
      p.name()
    ));
  }
  device
    .configure((dtype, IntDType::I32))
    .map_err(|e| format!("could not set {} on the device: {e:?}", p.name()))
}
