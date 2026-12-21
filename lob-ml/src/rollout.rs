//! Autoregressive generation with an event model, and a distributional comparison of the
//! generated continuations with the real ones.

use crate::blocks::BlockState;
use crate::detok::{Chosen, Detokenizer};
use crate::engine::Runtime;
use crate::event_net::{lvl_features, snapshot, EventCfg, EventNet, CTX_DIM};
use crate::model::{f32_tensor, to_vec};
use crate::rng::Rng;
use crate::tokens::{f, Quant, Target, Tokenizer, NONE, N_FIELDS};
use crate::train::{check_applied, RunInfo};
use burn::{
  module::Module,
  tensor::{Device, Int, Tensor, TensorData},
};
use burn_store::{BurnpackStore, ModuleSnapshot};
use lob_data::{kind, BookReplay, Episode, Rec};
use std::{collections::BTreeMap, error::Error, fs, path::Path};

const MAX_TRIES: usize = 200;

pub struct Rollout<'a> {
  net: &'a EventNet,
  cfg: &'a EventCfg,
  dev: &'a Device,
  temperature: f64,
  det: Detokenizer,
  rp: BookReplay,
  state: Vec<BlockState>,
  /// encoder output after the latest event, [1, 1, d]
  h: Tensor<3>,
  pub accepted: u64,
  pub rejected: BTreeMap<&'static str, u64>,
}

fn sample(logits: Vec<f32>, temperature: f64, rng: &mut Rng) -> u16 {
  let t = temperature.max(1e-3);
  let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
  let w: Vec<f64> = logits
    .iter()
    .map(|&l| ((l as f64 - max) / t).exp())
    .collect();
  let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
  let mut left = u * w.iter().sum::<f64>();
  for (i, p) in w.iter().enumerate() {
    left -= p;
    if left <= 0.0 {
      return i as u16;
    }
  }
  (w.len() - 1) as u16
}

impl<'a> Rollout<'a> {
  /// Read `prompt` from the start of an episode. The book uses all of it; the model's state is
  /// built from the last `cfg.window` events, starting from zero as in training.
  pub fn new(
    net: &'a EventNet,
    cfg: &'a EventCfg,
    dev: &'a Device,
    prompt: &[Rec],
    start_mid: u32,
    temperature: f64,
  ) -> Result<Self, String> {
    if prompt.is_empty() {
      return Err("empty prompt".into());
    }
    let mut tk = Tokenizer::new(Quant::standard(), start_mid);
    let mut rp = BookReplay::new();
    let mut state = net.enc.init_state(1, dev);
    let mut h = Tensor::zeros([1, 1, cfg.d_model], dev);
    let from = prompt.len().saturating_sub(cfg.window);
    for (i, r) in prompt.iter().enumerate() {
      let target = tk.push(r)?;
      rp.apply(r);
      if i >= from {
        h = Self::encode(
          net,
          cfg,
          dev,
          &target.tok,
          &snapshot(&rp, tk.book()),
          &mut state,
        );
      }
    }
    let t_us = prompt[prompt.len() - 1].t_us;
    Ok(Self {
      net,
      cfg,
      dev,
      temperature,
      det: Detokenizer::new(tk, t_us),
      rp,
      state,
      h,
      accepted: 0,
      rejected: BTreeMap::new(),
    })
  }

  fn encode(
    net: &EventNet,
    cfg: &EventCfg,
    dev: &Device,
    tok: &[u16; N_FIELDS],
    ctx: &[u8; CTX_DIM],
    state: &mut [BlockState],
  ) -> Tensor<3> {
    let ids: Vec<i64> = (0..N_FIELDS)
      .map(|fl| cfg.vocab.input_index(tok, fl))
      .collect();
    let ids = Tensor::<3, Int>::from_data(TensorData::new(ids, [1, 1, N_FIELDS]), dev);
    let ctx: Vec<f32> = ctx.iter().map(|&c| c as f32 / 32.0).collect(); // as `to_host`
    net
      .enc
      .step(ids, f32_tensor(ctx, [1, 1, CTX_DIM], dev), state)
  }

  fn draw(&self, col: usize, c: &Tensor<3>, rng: &mut Rng) -> u16 {
    let logits = to_vec(self.net.heads.column(col, c.clone()));
    sample(logits, self.temperature, rng)
  }

  fn advance(
    &self,
    c: Tensor<3>,
    fl: usize,
    tok: &[u16; N_FIELDS],
    chosen: Option<&Chosen>,
  ) -> Tensor<3> {
    let id = self.cfg.vocab.input_index(tok, fl - 1);
    let prev = Tensor::<2, Int>::from_data(TensorData::new(vec![id], [1, 1]), self.dev);
    let lvl = chosen.map(|ch| {
      f32_tensor(
        lvl_features(ch.lvl_n, ch.lvl_qty).to_vec(),
        [1, 1, 2],
        self.dev,
      )
    });
    self.net.heads.advance(c, fl, prev, lvl)
  }

  /// One attempt: sample the fields in head order; resolve the level after LEVEL.
  fn attempt(&mut self, rng: &mut Rng) -> Result<(Rec, Target), &'static str> {
    let mut tok = [NONE; N_FIELDS];
    let mut c = self.h.clone();
    tok[f::DT] = self.draw(0, &c, rng);
    c = self.advance(c, f::CLASS, &tok, None);
    tok[f::CLASS] = self.draw(1, &c, rng);
    let class = tok[f::CLASS];
    let (add, cancel) = (class < 2, class == 2 || class == 3);
    c = self.advance(c, f::CONT, &tok, None);
    if !cancel {
      tok[f::CONT] = self.draw(2, &c, rng);
    }
    c = self.advance(c, f::LEVEL, &tok, None);
    tok[f::LEVEL] = self.draw(if add { 3 } else { 4 }, &c, rng);
    let chosen = self.det.resolve(class, tok[f::LEVEL], rng)?;
    c = self.advance(c, f::POS, &tok, Some(&chosen));
    if !add {
      tok[f::POS] = self.draw(5, &c, rng);
    }
    c = self.advance(c, f::FULL, &tok, None);
    if !add {
      tok[f::FULL] = self.draw(6, &c, rng);
    }
    c = self.advance(c, f::QTY, &tok, None);
    if add || tok[f::FULL] == 0 {
      tok[f::QTY] = self.draw(7, &c, rng);
    }
    self.det.complete(chosen, &tok, rng)
  }

  /// Generate the next event. Impossible samples are redrawn as a whole.
  pub fn next(&mut self, rng: &mut Rng) -> Result<Rec, String> {
    for _ in 0..MAX_TRIES {
      match self.attempt(rng) {
        Ok((r, target)) => {
          self.rp.apply(&r);
          let ctx = snapshot(&self.rp, self.det.tokenizer().book());
          self.h = Self::encode(
            self.net,
            self.cfg,
            self.dev,
            &target.tok,
            &ctx,
            &mut self.state,
          );
          self.accepted += 1;
          return Ok(r);
        }
        Err(why) => *self.rejected.entry(why).or_default() += 1,
      }
    }
    Err(format!(
      "no valid event in {MAX_TRIES} tries: {:?}",
      self.rejected
    ))
  }
}

// ------------------------------------------------------------------ fidelity

const METRICS: [&str; 5] = [
  "log dt",
  "spread",
  "touch qty",
  "mid move/50",
  "event class",
];

#[derive(Default)]
struct Stats([Vec<f64>; 5]);

/// Statistics of `cont`, starting from the book left by `prompt`.
fn measure(prompt: &[Rec], cont: &[Rec], s: &mut Stats) {
  let mut rp = BookReplay::new();
  prompt.iter().for_each(|r| rp.apply(r));
  let mut last_t = prompt.last().map_or(0, |r| r.t_us);
  let mut mid0 = None;
  for (i, r) in cont.iter().enumerate() {
    rp.apply(r);
    s.0[0].push((r.t_us.saturating_sub(last_t) as f64).ln_1p());
    last_t = r.t_us;
    let class = match r.kind {
      kind::ADD => r.side,
      kind::CANCEL => 2 + r.side,
      _ => 4 + r.side,
    };
    s.0[4].push(class as f64);
    if let (Some(b), Some(a)) = (rp.best_bid(), rp.best_ask()) {
      s.0[1].push(a.0 as f64 - b.0 as f64);
      s.0[2].push((b.1.qty as f64).ln_1p());
      s.0[2].push((a.1.qty as f64).ln_1p());
      if i % 50 == 0 {
        let mid = (a.0 as f64 + b.0 as f64) / 2.0;
        if let Some(m) = mid0 {
          s.0[3].push(mid - m);
        }
        mid0 = Some(mid);
      }
    }
  }
}

/// Wasserstein-1 distance through 200 quantiles.
fn w1(a: &[f64], b: &[f64]) -> f64 {
  if a.is_empty() || b.is_empty() {
    return f64::NAN;
  }
  let sorted = |v: &[f64]| {
    let mut v = v.to_vec();
    v.sort_by(|x, y| x.total_cmp(y));
    v
  };
  let (a, b) = (sorted(a), sorted(b));
  let at = |v: &[f64], i: usize| v[((i as f64 + 0.5) / 200.0 * v.len() as f64) as usize];
  (0..200).map(|i| (at(&a, i) - at(&b, i)).abs()).sum::<f64>() / 200.0
}

/// Total variation between class frequencies.
fn tv(a: &[f64], b: &[f64]) -> f64 {
  if a.is_empty() || b.is_empty() {
    return f64::NAN;
  }
  let freq =
    |v: &[f64], c: usize| v.iter().filter(|&&x| x as usize == c).count() as f64 / v.len() as f64;
  (0..6).map(|c| (freq(a, c) - freq(b, c)).abs()).sum::<f64>() / 2.0
}

// ------------------------------------------------------------------ command

pub fn run(
  run_dir: &Path,
  data: &Path,
  prompts: usize,
  events: usize,
  temperature: f64,
  seed: u64,
) -> Result<(), Box<dyn Error>> {
  let info: RunInfo = serde_json::from_slice(&fs::read(run_dir.join("run.json"))?)?;
  if info.objective != "event" {
    return Err(format!("rollout needs an event run, this one is {}", info.objective).into());
  }
  let cfg: EventCfg = serde_json::from_slice(&fs::read(run_dir.join("event.json"))?)?;
  cfg.validate()?;
  let rt = Runtime::new(1, info.precision, info.seed)?;
  let mut net = EventNet::new(&cfg, &rt.plain);
  let path = run_dir.join("model.bpk");
  let res = net.load_from(&mut BurnpackStore::from_file(&path))?;
  check_applied(&path.display().to_string(), &res)?;
  let net = net.valid();

  let mut rng = Rng::new(seed);
  // index 0 = generated, 1 and 2 = two disjoint halves of the real continuations
  let mut gen = Stats::default();
  let mut real = Stats::default();
  let mut halves = [Stats::default(), Stats::default()];
  let (mut done, mut accepted) = (0usize, 0u64);
  let mut rejected: BTreeMap<&'static str, u64> = BTreeMap::new();

  for k in 0..prompts.max(2) {
    if info.test.is_empty() {
      return Err("the run has no test episodes".into());
    }
    let name = &info.test[k % info.test.len()];
    let ep = Episode::load(&data.join(name))?;
    let warm = ep.warmup_us();
    let first = ep.events.partition_point(|r| r.t_us < warm).max(cfg.window);
    let Some(last) = ep.events.len().checked_sub(events).filter(|&l| l > first) else {
      eprintln!("skipped {name}: too few events after the warm-up");
      continue;
    };
    let cut = first + rng.below(last - first + 1);
    let prompt = &ep.events[..cut];
    let truth = &ep.events[cut..cut + events];

    let mut roll = Rollout::new(
      &net,
      &cfg,
      &rt.plain,
      prompt,
      ep.manifest.start_mid,
      temperature,
    )?;
    let mut out = Vec::with_capacity(events);
    for _ in 0..events {
      match roll.next(&mut rng) {
        Ok(r) => out.push(r),
        Err(e) => {
          eprintln!("{name}: stopped after {} events: {e}", out.len());
          break;
        }
      }
    }
    measure(prompt, &out, &mut gen);
    measure(prompt, truth, &mut real);
    measure(prompt, truth, &mut halves[done % 2]);
    accepted += roll.accepted;
    for (why, n) in roll.rejected {
      *rejected.entry(why).or_default() += n;
    }
    done += 1;
    println!(
      "prompt {done}: {name} at event {cut}, generated {}",
      out.len()
    );
  }
  if done < 2 {
    return Err("fewer than 2 usable prompts: lower --events".into());
  }

  let total_rejected: u64 = rejected.values().sum();
  println!(
    "\n{accepted} events accepted, {total_rejected} attempts rejected ({:.1}%)",
    100.0 * total_rejected as f64 / (accepted + total_rejected).max(1) as f64
  );
  for (why, n) in &rejected {
    println!("  {n:>7}  {why}");
  }
  println!(
    "\n{:<14} {:>12} {:>14}",
    "distance", "model-real", "real-real"
  );
  for (i, name) in METRICS.iter().enumerate() {
    let dist = |a: &Stats, b: &Stats| {
      if i == 4 {
        tv(&a.0[i], &b.0[i])
      } else {
        w1(&a.0[i], &b.0[i])
      }
    };
    println!(
      "{name:<14} {:>12.4} {:>14.4}",
      dist(&gen, &real),
      dist(&halves[0], &halves[1])
    );
  }
  println!(
    "real-real is the sampling noise between two sets of real continuations (a rough floor)"
  );
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::arch::preset;
  use crate::event_net::Vocab;
  use lob_data::side;

  fn setup(dev: &Device) -> (EventCfg, EventNet, Vec<Rec>) {
    let cfg = EventCfg {
      arch: preset("mamba3").unwrap(),
      d_model: 32,
      window: 32,
      vocab: Vocab::from_quant(&Quant::standard()),
    };
    let net = EventNet::new(&cfg, dev);
    let prompt = (0..24u32)
      .map(|i| {
        let s = if i % 2 == 0 { side::BID } else { side::ASK };
        let price = if s == side::BID {
          100 - (i / 4)
        } else {
          102 + (i / 4)
        };
        Rec {
          t_us: 10 * i as u64,
          id: i + 1,
          aux: 0,
          price,
          qty: 5,
          kind: kind::ADD,
          side: s,
          _pad: [0; 6],
        }
      })
      .collect();
    (cfg, net, prompt)
  }

  #[test]
  fn encoder_steps_match_the_training_forward() {
    let dev = Device::default();
    let (cfg, net, _) = setup(&dev);
    let t = 9usize;
    let ids: Vec<i64> = (0..t * N_FIELDS).map(|i| (i % 2) as i64).collect();
    let tok = Tensor::<3, Int>::from_data(TensorData::new(ids, [1, t, N_FIELDS]), &dev);
    let ctx = f32_tensor(
      (0..t * CTX_DIM).map(|i| (i % 7) as f32 / 7.0).collect(),
      [1, t, CTX_DIM],
      &dev,
    );
    let want = to_vec(net.enc.forward(tok.clone(), ctx.clone()));
    let mut st = net.enc.init_state(1, &dev);
    for i in 0..t {
      let got = to_vec(net.enc.step(
        tok.clone().narrow(1, i, 1),
        ctx.clone().narrow(1, i, 1),
        &mut st,
      ));
      for (a, b) in got
        .iter()
        .zip(&want[i * cfg.d_model..(i + 1) * cfg.d_model])
      {
        assert!((a - b).abs() < 1e-4, "step {i}: {a} vs {b}");
      }
    }
  }

  #[test]
  fn an_untrained_model_still_generates_a_valid_stream() {
    let dev = Device::default();
    let (cfg, net, prompt) = setup(&dev);
    let mut roll = Rollout::new(&net, &cfg, &dev, &prompt, 101, 1.0).unwrap();
    let mut rng = Rng::new(3);
    let mut rp = BookReplay::new();
    prompt.iter().for_each(|r| rp.apply(r));
    for _ in 0..50 {
      let r = roll.next(&mut rng).unwrap();
      rp.apply(&r);
      assert_eq!(rp.errors, 0, "{r:?}");
    }
  }
}
