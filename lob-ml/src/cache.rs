//! On-disk cache of featurised episodes.
//!
//! Replaying an episode's event log into features is pure CPU work and is repeated by every
//! training run (and again for each held-out-model run). The features do not depend on the
//! window, horizon or any training setting, so they are computed once and stored next to
//! the episode as `features-v1.bin`. The cache is keyed by a fingerprint of the episode
//! (seed, counts, and the size and modification time of `events.bin`), so regenerating an
//! episode invalidates it automatically. Bump `FEATURE_VERSION` when `features.rs` changes.

use crate::features::{EpisodeData, N_FEATURES};
use lob_data::Manifest;
use lob_proto::ModelKind;
use std::{fs, io, path::Path, time::UNIX_EPOCH};

pub const FEATURE_VERSION: u32 = 1;
pub const CACHE_FILE: &str = "features-v2.bin";
const MAGIC: &[u8] = b"LOBF";

pub fn fingerprint(dir: &Path, m: &Manifest) -> io::Result<Vec<u8>> {
  let meta = fs::metadata(dir.join(lob_data::EVENTS_FILE))?;
  let mtime = meta
    .modified()?
    .duration_since(UNIX_EPOCH)
    .map(|d| d.as_nanos())
    .unwrap_or(0);
  let mut fp = Vec::new();
  for v in [
    FEATURE_VERSION as u64,
    N_FEATURES as u64,
    m.seed,
    m.n_events,
    m.latent_rows,
    m.latent_period_us,
    meta.len(),
  ] {
    fp.extend(v.to_le_bytes());
  }
  fp.extend(mtime.to_le_bytes());
  Ok(fp)
}

pub fn store(dir: &Path, fp: &[u8], d: &EpisodeData) -> io::Result<()> {
  let mut out = Vec::with_capacity(d.feats.len() * 4 + d.mid.len() * 8 + d.hidden.len() * 4 + 256);
  out.extend_from_slice(MAGIC);
  out.extend((fp.len() as u32).to_le_bytes());
  out.extend_from_slice(fp);
  out.push(
    ModelKind::ALL
      .iter()
      .position(|k| *k == d.kind)
      .unwrap_or(0) as u8,
  );
  for v in [
    d.steps as u64,
    d.warmup_steps as u64,
    d.hidden_names.len() as u64,
  ] {
    out.extend(v.to_le_bytes());
  }
  for n in &d.hidden_names {
    out.extend((n.len() as u32).to_le_bytes());
    out.extend_from_slice(n.as_bytes());
  }
  out.extend_from_slice(bytemuck::cast_slice::<f32, u8>(&d.feats));
  out.extend_from_slice(bytemuck::cast_slice::<f64, u8>(&d.mid));
  out.extend_from_slice(bytemuck::cast_slice::<f32, u8>(&d.hidden));
  // write then rename, so a concurrent reader never sees a half-written file
  let tmp = dir.join(format!("features.{}.tmp", std::process::id()));
  fs::write(&tmp, &out)?;
  fs::rename(tmp, dir.join(CACHE_FILE))
}

struct Cursor<'a> {
  b: &'a [u8],
  pos: usize,
}

impl<'a> Cursor<'a> {
  fn take(&mut self, n: usize) -> Option<&'a [u8]> {
    let s = self.b.get(self.pos..self.pos.checked_add(n)?)?;
    self.pos += n;
    Some(s)
  }
  fn u32(&mut self) -> Option<u32> {
    Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
  }
  fn u64(&mut self) -> Option<u64> {
    Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
  }
}

/// The cached features, or None if there is no cache, it is stale, or it is damaged.
pub fn load(dir: &Path, fp: &[u8], name: String) -> Option<EpisodeData> {
  load_checked(dir, fp, name).ok()
}

/// Like `load`, but says why a cache was rejected (for tests and debugging).
pub fn load_checked(dir: &Path, fp: &[u8], name: String) -> Result<EpisodeData, String> {
  let path = dir.join(CACHE_FILE);
  let bytes = fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
  let mut c = Cursor { b: &bytes, pos: 0 };
  let bad = |what: &str| format!("damaged cache: {what}");
  if c.take(4).ok_or_else(|| bad("no magic"))? != MAGIC {
    return Err(bad("wrong magic"));
  }
  let n = c.u32().ok_or_else(|| bad("no fingerprint length"))? as usize;
  if c.take(n).ok_or_else(|| bad("short fingerprint"))? != fp {
    return Err("stale cache: fingerprint differs".into());
  }
  let kind_idx = c.take(1).ok_or_else(|| bad("no model kind"))?[0] as usize;
  let kind = *ModelKind::ALL
    .get(kind_idx)
    .ok_or_else(|| bad("unknown model kind"))?;
  let mut head = [0usize; 3];
  for h in &mut head {
    let v = c.u64().ok_or_else(|| bad("short header"))?;
    *h = usize::try_from(v).map_err(|_| bad("header value too large"))?;
  }
  let [steps, warmup_steps, n_hidden] = head;
  // every name costs at least its 4-byte length, so this bounds the allocation below
  if n_hidden > (bytes.len() - c.pos) / 4 {
    return Err(bad("hidden-name count exceeds the file"));
  }
  let mut hidden_names = Vec::with_capacity(n_hidden);
  for _ in 0..n_hidden {
    let len = c.u32().ok_or_else(|| bad("short name length"))? as usize;
    let raw = c.take(len).ok_or_else(|| bad("short name"))?;
    hidden_names.push(String::from_utf8(raw.to_vec()).map_err(|_| bad("name is not utf-8"))?);
  }
  let sizes = (
    steps.checked_mul(N_FEATURES).and_then(|v| v.checked_mul(4)),
    steps.checked_mul(8),
    steps.checked_mul(n_hidden).and_then(|v| v.checked_mul(4)),
  );
  let (Some(fb), Some(mb), Some(hb)) = sizes else {
    return Err(bad("sizes overflow"));
  };
  let feats =
    bytemuck::pod_collect_to_vec::<u8, f32>(c.take(fb).ok_or_else(|| bad("short features"))?);
  let mid = bytemuck::pod_collect_to_vec::<u8, f64>(c.take(mb).ok_or_else(|| bad("short mid"))?);
  let hidden =
    bytemuck::pod_collect_to_vec::<u8, f32>(c.take(hb).ok_or_else(|| bad("short hidden"))?);
  if c.pos != bytes.len() {
    return Err(bad(&format!("{} trailing bytes", bytes.len() - c.pos)));
  }
  Ok(EpisodeData {
    name,
    kind,
    steps,
    warmup_steps,
    feats,
    mid,
    hidden_names,
    hidden,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn round_trip_and_staleness() {
    let dir = std::env::temp_dir().join(format!("lob-ml-cache-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let d = EpisodeData {
      name: "ep-0".into(),
      kind: ModelKind::Hawkes,
      steps: 3,
      warmup_steps: 1,
      feats: (0..3 * N_FEATURES).map(|i| i as f32).collect(),
      mid: vec![f64::NAN, 100.5, 101.0],
      hidden_names: vec!["exc_buy".into(), "exc_sell".into()],
      hidden: vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    };
    store(&dir, b"fingerprint-a", &d).unwrap();
    let back = load_checked(&dir, b"fingerprint-a", "ep-0".into()).unwrap();
    assert_eq!(back.kind, d.kind);
    assert_eq!((back.steps, back.warmup_steps), (3, 1));
    assert_eq!(back.feats, d.feats);
    assert!(back.mid[0].is_nan() && back.mid[2] == 101.0);
    assert_eq!(back.hidden_names, d.hidden_names);
    assert_eq!(back.hidden, d.hidden);
    // a different fingerprint (episode regenerated) must not match
    assert!(load(&dir, b"fingerprint-b", "ep-0".into()).is_none());

    // truncated, extended and absurd-size files are rejected without panicking
    let path = dir.join(CACHE_FILE);
    let good = fs::read(&path).unwrap();
    fs::write(&path, &good[..good.len() - 1]).unwrap();
    assert!(load(&dir, b"fingerprint-a", "ep-0".into()).is_none());
    let mut longer = good.clone();
    longer.push(0);
    fs::write(&path, &longer).unwrap();
    assert!(load(&dir, b"fingerprint-a", "ep-0".into()).is_none());
    let mut huge = good.clone();
    let steps_at = 4 + 4 + b"fingerprint-a".len() + 1; // magic, fp length, fp, kind
    huge[steps_at..steps_at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    fs::write(&path, &huge).unwrap();
    assert!(load(&dir, b"fingerprint-a", "ep-0".into()).is_none());

    let _ = fs::remove_dir_all(dir); // last: nothing may touch the directory after this
  }
}
