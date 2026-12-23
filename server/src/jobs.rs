//! Runs one `lob-ml` job at a time as a child process. Start the server from the
//! workspace root; `LOB_ML_BIN` overrides the binary (e.g. a GPU build).

use actix_web::{http::header, web, HttpRequest, HttpResponse};
use lob_proto::ml::*;
use parking_lot::Mutex;
use serde_json::Value;
use std::{
  io::{BufRead, BufReader, Read},
  process::{Child, Command, Stdio},
  sync::Arc,
  time::Duration,
};

#[derive(Default)]
pub struct Jobs {
  status: Arc<Mutex<JobStatus>>,
  child: Arc<Mutex<Option<Child>>>,
}

/// Names become paths and arguments: no separators, dots or leading dashes.
fn name_ok(s: &str) -> bool {
  !s.is_empty()
    && s.len() <= 64
    && !s.starts_with('-')
    && s
      .chars()
      .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

/// Refuse requests sent by other websites open in the same browser.
fn local(req: &HttpRequest) -> bool {
  req.headers().get(header::ORIGIN).is_none_or(|o| {
    let o = o.to_str().unwrap_or("");
    let host = o.split("//").nth(1).unwrap_or("").split(':').next();
    matches!(host, Some("127.0.0.1" | "localhost"))
  })
}

fn args(spec: &JobSpec) -> Option<(Vec<String>, u32)> {
  let s = |v: &str| v.to_string();
  match spec {
    JobSpec::Train {
      data,
      run,
      objective,
      arch,
      steps,
      batch,
      lr,
      window,
      horizon,
      seed,
    } => {
      if ![data, run, objective, arch].iter().all(|x| name_ok(x)) {
        return None;
      }
      let mut a = vec![s("train"), data.clone(), s("--out"), format!("runs/{run}")];
      for (k, v) in [
        ("--objective", objective.clone()),
        ("--arch", arch.clone()),
        ("--steps", steps.to_string()),
        ("--batch", batch.to_string()),
        ("--lr", lr.to_string()),
        ("--window", window.to_string()),
        ("--horizon", horizon.to_string()),
        ("--seed", seed.to_string()),
      ] {
        a.extend([s(k), v]);
      }
      Some((a, *steps))
    }
    JobSpec::Probe { data, run } => (name_ok(data) && name_ok(run))
      .then(|| (vec![s("probe"), format!("runs/{run}"), data.clone()], 0)),
  }
}

/// "step   50/2000  masked loss 0.5 ..." -> (50, 0.5)
fn progress(line: &str) -> Option<(u32, f64)> {
  let mut words = line.strip_prefix("step")?.split_whitespace();
  let step = words.next()?.split('/').next()?.parse().ok()?;
  Some((step, words.find_map(|w| w.parse().ok())?))
}

fn follow(r: impl Read + Send + 'static, status: Arc<Mutex<JobStatus>>) {
  std::thread::spawn(move || {
    for line in BufReader::new(r).lines().map_while(Result::ok) {
      let mut s = status.lock();
      if let Some((step, loss)) = progress(&line) {
        s.step = step;
        s.losses.push((step, loss));
      }
      s.log.push(line);
      if s.log.len() > 200 {
        s.log.remove(0);
      }
    }
  });
}

async fn start(req: HttpRequest, body: web::Bytes, jobs: web::Data<Jobs>) -> HttpResponse {
  if !local(&req) {
    return HttpResponse::Forbidden().finish();
  }
  let Some((argv, steps)) = postcard::from_bytes(&body).ok().and_then(|s| args(&s)) else {
    return HttpResponse::BadRequest().body("Names may only use letters, digits, - and _");
  };
  let mut slot = jobs.child.lock();
  if slot.is_some() {
    return HttpResponse::Conflict().body("A job is already running");
  }
  let bin = std::env::var("LOB_ML_BIN").unwrap_or_else(|_| "target/release/lob-ml".into());
  let spawned = Command::new(&bin)
    .args(argv)
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .spawn();
  let mut child = match spawned {
    Ok(c) => c,
    Err(e) => return HttpResponse::InternalServerError().body(format!("Cannot start {bin}: {e}")),
  };
  *jobs.status.lock() = JobStatus {
    state: JobState::Running,
    steps,
    ..Default::default()
  };
  if let Some(out) = child.stdout.take() {
    follow(out, jobs.status.clone());
  }
  if let Some(err) = child.stderr.take() {
    follow(err, jobs.status.clone());
  }
  *slot = Some(child);
  drop(slot);

  let (child, status) = (jobs.child.clone(), jobs.status.clone());
  std::thread::spawn(move || loop {
    std::thread::sleep(Duration::from_millis(200));
    let mut slot = child.lock();
    let Some(c) = slot.as_mut() else { break };
    let state = match c.try_wait() {
      Ok(None) => continue,
      Ok(Some(x)) if x.success() => JobState::Done,
      Ok(Some(x)) => JobState::Failed(x.to_string()),
      Err(e) => JobState::Failed(e.to_string()),
    };
    let mut s = status.lock();
    if s.state == JobState::Running {
      s.state = state;
    }
    *slot = None;
    break;
  });
  HttpResponse::Ok().finish()
}

async fn stop(req: HttpRequest, jobs: web::Data<Jobs>) -> HttpResponse {
  if !local(&req) {
    return HttpResponse::Forbidden().finish();
  }
  if let Some(c) = jobs.child.lock().as_mut() {
    jobs.status.lock().state = JobState::Stopped;
    let _ = c.kill();
  }
  HttpResponse::Ok().finish()
}

fn encode<T: serde::Serialize>(v: &T) -> HttpResponse {
  match postcard::to_allocvec(v) {
    Ok(b) => HttpResponse::Ok().body(b),
    Err(e) => HttpResponse::InternalServerError().body(e.to_string()),
  }
}

async fn status(jobs: web::Data<Jobs>) -> HttpResponse {
  encode(&*jobs.status.lock())
}

fn summary(dir: std::path::PathBuf) -> Option<RunSummary> {
  let json = |f: &str| serde_json::from_slice::<Value>(&std::fs::read(dir.join(f)).ok()?).ok();
  let (info, m) = (json("run.json")?, json("metrics.json")?);
  let gain = m["suite"]["direction"].as_array().and_then(|rows| {
    let r = rows.iter().find(|r| {
      r["eval_set"]
        .as_str()
        .is_some_and(|s| s.starts_with("test"))
    })?;
    Some(r["acc_encoder"].as_f64()? - r["acc_random"].as_f64()?)
  });
  Some(RunSummary {
    name: dir.file_name()?.to_string_lossy().into_owned(),
    objective: info["objective"].as_str()?.into(),
    arch: info["net"]["arch"]["name"].as_str().unwrap_or("?").into(),
    accuracy: m["test"]["accuracy"].as_f64(),
    ic: m["test"]["ic"][0]["ic"].as_f64(),
    test_loss: ["test_masked_loss", "test_jepa_loss"]
      .iter()
      .find_map(|k| m[*k].as_f64())
      .or_else(|| m["test_event"]["bits_per_event"].as_f64()),
    probe_gain: gain,
  })
}

async fn runs() -> HttpResponse {
  let mut v: Vec<RunSummary> = std::fs::read_dir("runs")
    .into_iter()
    .flatten()
    .flatten()
    .filter_map(|e| summary(e.path()))
    .collect();
  v.sort_by(|a, b| a.name.cmp(&b.name));
  encode(&v)
}

pub fn routes(cfg: &mut web::ServiceConfig) {
  cfg
    .route("/ml/job", web::post().to(start))
    .route("/ml/job", web::get().to(status))
    .route("/ml/stop", web::post().to(stop))
    .route("/ml/runs", web::get().to(runs));
}
