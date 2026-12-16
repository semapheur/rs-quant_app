use bytes::Bytes;
use lob_core::*;
use lob_proto::*;
use lob_sim::*;
use parking_lot::RwLock;
use std::{
  sync::Arc,
  time::{Duration, Instant},
};
use tokio::sync::watch;

pub type History = Arc<RwLock<Vec<Candle>>>;

const MAX_PRICE: Price = 100_000;
const ORDER_CAP: usize = 1 << 20;
const START_MID: Price = 50_000;

fn to_sim(p: &SimParams) -> Params {
  Params {
    limit: p.limit,
    market: p.market,
    cancel: p.cancel,
    offset_scale: p.offset_scale,
    market_size: p.market_size,
    limit_size: p.limit_size,
    size_alpha: p.size_alpha,
    size_cap: p.size_cap,
    flow_persist: p.flow_persist,
    vol_kappa: p.vol_kappa,
    vol_sigma: p.vol_sigma,
    fund_sigma: p.fund_sigma,
    fund_weight: p.fund_weight,
    offset_alpha: p.offset_alpha,
    tod_amp: p.tod_amp,
    tod_period_s: p.tod_period_s,
    vol_liq: p.vol_liq,
    jump_rate: p.jump_rate,
    jump_scale: p.jump_scale,
    jump_kick: p.jump_kick,
  }
}

/// Clamp whatever the client sent to values the engine can safely run with.
fn sanitize(p: SimParams) -> SimParams {
  let d = SimParams::default();
  let f = |v: f64, lo: f64, hi: f64, fallback: f64| {
    if v.is_finite() {
      v.clamp(lo, hi)
    } else {
      fallback
    }
  };
  // 0 = feature off, otherwise a tail index above 1 (the mean must exist)
  let alpha = |v: f64, fallback: f64| {
    if !v.is_finite() {
      fallback
    } else if v < 1.1 {
      0.0
    } else {
      v.min(20.0)
    }
  };
  let vol_kappa = f(p.vol_kappa, 0.001, 10.0, d.vol_kappa);
  SimParams {
    limit: f(p.limit, 0.1, 10_000.0, d.limit),
    market: f(p.market, 0.0, 10_000.0, d.market),
    cancel: f(p.cancel, 0.01, 100.0, d.cancel),
    offset_scale: f(p.offset_scale, 0.1, 1_000.0, d.offset_scale),
    market_size: p.market_size.clamp(1, 1_000_000),
    limit_size: p.limit_size.clamp(1, 1_000_000),
    size_alpha: alpha(p.size_alpha, d.size_alpha),
    size_cap: p.size_cap.clamp(1, 1_000_000),
    flow_persist: f(p.flow_persist, 0.0, 1.0, d.flow_persist),
    vol_kappa,
    vol_sigma: f(p.vol_sigma, 0.0, (2.0 * vol_kappa).sqrt(), d.vol_sigma), // stationary std <= 1
    fund_sigma: f(p.fund_sigma, 0.0, 100.0, d.fund_sigma),
    fund_weight: f(p.fund_weight, 0.0, 1.0, d.fund_weight),
    offset_alpha: alpha(p.offset_alpha, d.offset_alpha),
    tod_amp: f(p.tod_amp, 0.0, 0.95, d.tod_amp),
    tod_period_s: f(p.tod_period_s, 10.0, 86_400.0, d.tod_period_s),
    vol_liq: f(p.vol_liq, 0.0, 1.5, d.vol_liq),
    jump_rate: f(p.jump_rate, 0.0, 10.0, d.jump_rate),
    jump_scale: f(p.jump_scale, 0.1, 1_000.0, d.jump_scale),
    jump_kick: f(p.jump_kick, 0.0, 2.0, d.jump_kick),
  }
}

fn on_trade(
  current: &mut Option<Candle>,
  done: &mut Vec<Candle>,
  t_us: u64,
  price: u32,
  quantity: u32,
) {
  let bucket = t_us / BASE_US * BASE_US;
  if let Some(c) = current.as_mut() {
    if c.t_us == bucket {
      c.add_trade(price, quantity);
      return;
    }
  }
  if let Some(prev) = current.take() {
    done.push(prev);
  }
  *current = Some(Candle::new(bucket, price, quantity));
}

pub fn spawn(
  tx: watch::Sender<Bytes>,
  ctl: crossbeam_channel::Receiver<Control>,
  history: History,
) {
  std::thread::Builder::new()
    .name("engine".into())
    .spawn(move || {
      let mut params = SimParams::default();
      let mut book = Book::new(MAX_PRICE, ORDER_CAP);
      let mut sim = Sim::new(42, to_sim(&params), START_MID);
      let mut events: Vec<Event> = Vec::with_capacity(1024);
      let (mut bids, mut asks) = (Vec::with_capacity(64), Vec::with_capacity(64));
      let mut snap = Snapshot::default();
      let mut encoding: Vec<u8> = Vec::with_capacity(4096);

      let mut current: Option<Candle> = None;
      let mut pending: Vec<Candle> = Vec::new();

      let (mut sim_t, mut speed, mut paused) = (0.0f64, 1.0f64, false);
      let mut last = Instant::now();
      let publish_every = Duration::from_millis(16);
      let mut next_pub = Instant::now();

      loop {
        while let Ok(c) = ctl.try_recv() {
          match c {
            Control::Pause(p) => paused = p,
            Control::SetSpeed(s) => {
              if s.is_finite() {
                speed = s.clamp(0.0, 100.0);
              }
            }
            Control::SetParams(p) => {
              params = sanitize(p);
              sim.p = to_sim(&params);
            }
            Control::Reset(seed) => {
              book = Book::new(100_000, 1 << 20);
              sim = Sim::new(seed, sim.p, 50_000);
              sim_t = 0.0;
              current = None;
              pending.clear();
              history.write().clear();
              snap.trades.clear();
              snap.epoch += 1;
            }
          }
        }
        let now = Instant::now();
        let wall_dt = now.duration_since(last).as_secs_f64();
        last = now;

        if !paused {
          let target = sim_t + wall_dt * speed;
          while sim_t < target {
            events.clear();
            sim_t += sim.step(&mut book, &mut events);
            let t_us = (sim_t * 1e6) as u64;

            for e in &events {
              if let Event::Trade {
                price,
                quantity,
                taker_side,
                ..
              } = *e
              {
                snap.trades.push(TradeMsg {
                  t_us,
                  price,
                  quantity,
                  buyer_initiated: taker_side == Side::Bid,
                });
                on_trade(&mut current, &mut pending, t_us, price, quantity);
              }
            }
          }
        }

        if now >= next_pub {
          book.depth(Side::Bid, 25, &mut bids);
          book.depth(Side::Ask, 25, &mut asks);
          snap.seq += 1;
          snap.sim_time_s = sim_t;
          snap.params = params;
          snap.speed = speed;
          snap.paused = paused;
          snap.bids.clear();
          snap.bids.extend_from_slice(&bids);
          snap.asks.clear();
          snap.asks.extend_from_slice(&asks);

          snap.candles.clear();
          if !pending.is_empty() {
            history.write().extend_from_slice(&pending);
            snap.candles.append(&mut pending);
          }
          if let Some(c) = current {
            snap.candles.push(c);
          }

          encoding.clear();
          encoding = postcard::to_extend(&snap, encoding).unwrap();
          let _ = tx.send(Bytes::copy_from_slice(&encoding));

          snap.trades.clear();
          next_pub += publish_every;
          if next_pub < now {
            next_pub = now + publish_every;
          }
        }
        std::thread::sleep(Duration::from_micros(200)); // or spin/yield for lower jitter
      }
    })
    .unwrap();
}
