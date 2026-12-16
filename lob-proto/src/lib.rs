pub mod stats;

use serde::{Deserialize, Serialize};

pub const BASE_US: u64 = 100_000; // base resolution: 100ms of sim time

#[derive(Serialize, Deserialize, Clone, Default, PartialEq, Debug)]
pub struct TradeMsg {
  pub t_us: u64,
  pub price: u32,
  pub quantity: u32,
  pub buyer_initiated: bool,
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Debug)]
pub struct SimParams {
  pub limit: f64,
  pub market: f64,
  pub cancel: f64,
  pub offset_scale: f64,
  pub market_size: u32,
  pub limit_size: u32,
  pub size_alpha: f64,
  pub size_cap: u32,
  pub flow_persist: f64,
  pub vol_kappa: f64,
  pub vol_sigma: f64,
  pub fund_sigma: f64,
  pub fund_weight: f64,
  pub offset_alpha: f64,
  pub tod_amp: f64,
  pub tod_period_s: f64,
  pub vol_liq: f64,
  pub jump_rate: f64,
  pub jump_scale: f64,
  pub jump_kick: f64,
}

impl Default for SimParams {
  fn default() -> Self {
    Self {
      limit: 200.0,
      market: 40.0,
      cancel: 0.5,
      offset_scale: 6.0,
      market_size: 5,
      limit_size: 10,
      size_alpha: 2.2,
      size_cap: 200,
      flow_persist: 0.6,
      vol_kappa: 0.01,
      vol_sigma: 0.12,
      fund_sigma: 0.5,
      fund_weight: 0.3,
      offset_alpha: 2.5,
      tod_amp: 0.3,
      tod_period_s: 3600.0,
      vol_liq: 0.8,
      jump_rate: 0.02, // about one news event per 50 sim-seconds
      jump_scale: 3.0,
      jump_kick: 0.5,
    }
  }
}

#[derive(Serialize, Deserialize, Clone, Default, PartialEq, Debug)]
pub struct Snapshot {
  pub seq: u64,
  pub epoch: u32, // bumps on Reset so clients drop stale candles
  pub sim_time_s: f64,
  pub params: SimParams,
  pub speed: f64,
  pub paused: bool,
  pub bids: Vec<(u32, u64)>,
  pub asks: Vec<(u32, u64)>,
  pub trades: Vec<TradeMsg>,
  pub candles: Vec<Candle>,
}

#[derive(Serialize, Deserialize, Debug)]
pub enum Control {
  Pause(bool),
  SetSpeed(f64),
  SetParams(SimParams),
  Reset(u64),
}

#[derive(Serialize, Deserialize, Clone, Copy, Default, PartialEq, Debug)]
pub struct Candle {
  pub t_us: u64, // bucket start (sim time)
  pub open: u32,
  pub high: u32,
  pub low: u32,
  pub close: u32,
  pub volume: u64,
}

impl Candle {
  pub fn new(t_us: u64, price: u32, quantity: u32) -> Self {
    Self {
      t_us,
      open: price,
      high: price,
      low: price,
      close: price,
      volume: quantity as u64,
    }
  }

  pub fn add_trade(&mut self, price: u32, quantity: u32) {
    self.high = self.high.max(price);
    self.low = self.low.min(price);
    self.close = price;
    self.volume += quantity as u64;
  }

  // Merge a later candle into self
  pub fn merge(&mut self, later: &Candle) {
    self.high = self.high.max(later.high);
    self.low = self.low.min(later.low);
    self.close = later.close;
    self.volume += later.volume as u64;
  }
}

/// base must be sorted by t_us wutg unique timestamps
pub fn aggregate(base: &[Candle], interval_us: u64) -> Vec<Candle> {
  let mut out: Vec<Candle> =
    Vec::with_capacity(base.len() / (interval_us / BASE_US).max(1) as usize + 1);

  for c in base {
    let bucket = c.t_us / interval_us * interval_us;
    match out.last_mut() {
      Some(last) if last.t_us == bucket => last.merge(c),
      _ => out.push(Candle { t_us: bucket, ..*c }),
    }
  }
  out
}

/// Insert or replace a base candle
pub fn upsert(base: &mut Vec<Candle>, c: Candle) {
  match base.last().map(|l| l.t_us) {
    Some(t) if t == c.t_us => *base.last_mut().unwrap() = c,
    Some(t) if t > c.t_us => {
      if let Ok(i) = base.binary_search_by_key(&c.t_us, |x| x.t_us) {
        base[i] = c;
      }
    }
    _ => base.push(c),
  }
}

/// "500ms", "5s", "1.5m", "1h" -> microseconds, snapped to a multiple of BASE_US
pub fn parse_interval(s: &str) -> Option<u64> {
  let s = s.trim();
  let split = s.find(|c: char| !(c.is_ascii_digit() || c == '.'))?;
  let (num, unit) = s.split_at(split);
  let n: f64 = num.parse().ok()?;
  let unit_us = match unit.trim() {
    "ms" => 1e3,
    "s" => 1e6,
    "m" => 6e7,
    "h" => 3.6e9,
    _ => return None,
  };
  Some(((n * unit_us / BASE_US as f64).round().max(1.0)) as u64 * BASE_US)
}

#[cfg(test)]
mod tests {
  use super::*;
  use proptest::prelude::*;

  fn arb_base() -> impl Strategy<Value = Vec<Candle>> {
    prop::collection::vec((1u64..5, 1u32..1000, 1u32..1000, 1u32..50), 1..200).prop_map(|v| {
      let mut t = 0u64;
      v.into_iter()
        .map(|(gap, a, b, q)| {
          t += gap;
          Candle {
            t_us: t * BASE_US,
            open: a,
            high: a.max(b),
            low: a.min(b),
            close: b,
            volume: q as u64,
          }
        })
        .collect()
    })
  }

  proptest! {
      #[test]
      fn two_stage_equals_direct(base in arb_base(), k1 in 1u64..20, k2 in 1u64..20) {
          let (i1, i2) = (k1 * BASE_US, k1 * k2 * BASE_US);
          prop_assert_eq!(aggregate(&aggregate(&base, i1), i2), aggregate(&base, i2));
          let before: u64 = base.iter().map(|c| c.volume).sum();
          let after: u64 = aggregate(&base, i2).iter().map(|c| c.volume).sum();
          prop_assert_eq!(before, after);
      }
  }

  #[test]
  fn interval_parsing() {
    assert_eq!(parse_interval("1s"), Some(1_000_000));
    assert_eq!(parse_interval("500ms"), Some(500_000));
    assert_eq!(parse_interval("1.5m"), Some(90_000_000));
    assert_eq!(parse_interval("5"), None);
    assert_eq!(parse_interval("abc"), None);
  }
}
