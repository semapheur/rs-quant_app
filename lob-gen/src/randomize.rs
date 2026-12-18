//! Domain randomisation: draw a fresh parameter set per episode so that models
//! trained on the data cannot overfit to one simulator setting.

use lob_proto::{ModelConfig, ParamSpec};
use lob_sim::Draw;
use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Randomize {
  /// use the base config as is
  None,
  /// multiply each value by exp(f * N(0,1)) around the base config; 0 stays 0 (feature off stays off)
  Jitter(f64),
  /// draw every parameter from its whole schema range
  Full,
}

impl FromStr for Randomize {
  type Err = String;
  fn from_str(s: &str) -> Result<Self, String> {
    match s {
      "none" => Ok(Self::None),
      "full" => Ok(Self::Full),
      _ => s
        .strip_prefix("jitter:")
        .and_then(|f| f.parse::<f64>().ok())
        .filter(|f| f.is_finite() && *f >= 0.0)
        .map(Self::Jitter)
        .ok_or_else(|| format!("expected none, jitter:<fraction> or full, got '{s}'")),
    }
  }
}

fn full_draw(s: &ParamSpec, d: &mut Draw) -> f64 {
  let u = d.uni();
  // ranges spanning decades are drawn log-uniformly so small values get fair coverage
  let v = if s.min > 0.0 && s.max / s.min >= 20.0 {
    (s.min.ln() + u * (s.max.ln() - s.min.ln())).exp()
  } else {
    s.min + u * (s.max - s.min)
  };
  ((v / s.step).round() * s.step).clamp(s.min, s.max)
}

pub fn draw_config(base: &ModelConfig, mode: Randomize, d: &mut Draw) -> ModelConfig {
  let mut c = base.clone();
  for s in base.kind.info().specs {
    match mode {
      Randomize::None => {}
      Randomize::Jitter(f) => c.set(s.key, base.get(s.key) * (f * d.normal()).exp()),
      Randomize::Full => c.set(s.key, full_draw(s, d)),
    }
  }
  c.sanitized()
}

#[cfg(test)]
mod tests {
  use super::*;
  use lob_proto::ModelKind;

  #[test]
  fn parses_modes() {
    assert_eq!("none".parse(), Ok(Randomize::None));
    assert_eq!("full".parse(), Ok(Randomize::Full));
    assert_eq!("jitter:0.3".parse(), Ok(Randomize::Jitter(0.3)));
    assert!("jitter:x".parse::<Randomize>().is_err());
  }

  #[test]
  fn draws_stay_in_range_and_are_reproducible() {
    for kind in ModelKind::ALL {
      let base = ModelConfig::new(kind);
      let a = draw_config(&base, Randomize::Full, &mut Draw::new(5));
      let b = draw_config(&base, Randomize::Full, &mut Draw::new(5));
      assert_eq!(a, b);
      for s in kind.info().specs {
        let v = a.values[s.key];
        assert!(v >= s.min - 1e-9 && v <= s.max + 1e-9, "{} = {v}", s.key);
      }
    }
  }
}
