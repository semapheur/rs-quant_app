use bytes::Bytes;
use lob_core::*;
use lob_proto::*;
use lob_sim::build;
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

/// Turn whatever the client sent into a complete config the engine can safely run.
/// Every value is clamped to its schema range (NaN falls back to the default), and
/// the Stylized model's two extra rules are applied on top.
fn sanitize(c: ModelConfig) -> ModelConfig {
  let mut out = ModelConfig::new(c.kind);
  for s in c.kind.info().specs {
    out.set(s.key, c.get(s.key));
  }
  if c.kind == ModelKind::Stylized {
    // 0 = feature off, otherwise a tail index above 1 (the mean must exist)
    for k in ["size_alpha", "offset_alpha"] {
      if out.get(k) < 1.1 {
        out.set(k, 0.0);
      }
    }
    // stationary std of the log-intensity stays <= 1
    let cap = (2.0 * out.get("vol_kappa")).sqrt();
    let v = out.get("vol_sigma").min(cap);
    out.set("vol_sigma", v);
  }
  out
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
      let mut cfg = sanitize(ModelConfig::default());
      let mut seed = 42u64;
      let mut book = Book::new(MAX_PRICE, ORDER_CAP);
      let mut model = build(seed, &cfg, START_MID);
      let mut events: Vec<Event> = Vec::with_capacity(1024);
      let (mut bids, mut asks) = (Vec::with_capacity(64), Vec::with_capacity(64));
      let mut snap = Snapshot::default();
      snap.config = cfg.clone();
      let mut encoding: Vec<u8> = Vec::with_capacity(4096);

      let mut current: Option<Candle> = None;
      let mut pending: Vec<Candle> = Vec::new();

      let (mut sim_t, mut speed, mut paused) = (0.0f64, 1.0f64, false);
      let mut last = Instant::now();
      let publish_every = Duration::from_millis(16);
      let mut next_pub = Instant::now();

      loop {
        // A new seed or a different model starts a fresh book. Several controls can
        // arrive between ticks, so remember the need and restart once, afterwards.
        let mut restart = false;
        while let Ok(c) = ctl.try_recv() {
          match c {
            Control::Pause(p) => paused = p,
            Control::SetSpeed(s) => {
              if s.is_finite() {
                speed = s.clamp(0.0, 100.0);
              }
            }
            Control::SetConfig(new) => {
              let new = sanitize(new);
              if new.kind != cfg.kind {
                restart = true;
              } else {
                model.configure(&new);
              }
              cfg = new;
              snap.config = cfg.clone();
            }
            Control::Reset(s) => {
              seed = s;
              restart = true;
            }
          }
        }
        if restart {
          book = Book::new(MAX_PRICE, ORDER_CAP);
          model = build(seed, &cfg, START_MID);
          sim_t = 0.0;
          current = None;
          pending.clear();
          history.write().clear();
          snap.trades.clear();
          snap.epoch += 1; // clients drop stale candles and statistics
        }

        let now = Instant::now();
        let wall_dt = now.duration_since(last).as_secs_f64();
        last = now;

        if !paused {
          let target = sim_t + wall_dt * speed;
          while sim_t < target {
            events.clear();
            sim_t += model.step(&mut book, &mut events);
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
