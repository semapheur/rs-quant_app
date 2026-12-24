//! TikZ-style diagrams of the presets. Mirrors `lob-ml/src/arch.rs`: keep them in step.

use dioxus::prelude::*;

const RED: &str = "#fbd5d5";
const BLUE: &str = "#d6e4fb";
const GREEN: &str = "#d9f0d3";
const YELLOW: &str = "#fdf0c4";
const GRAY: &str = "#eeeeee";

#[derive(Clone, PartialEq)]
struct Node {
  title: String,
  sub: String,
  fill: &'static str,
}

fn n(title: impl Into<String>, sub: impl Into<String>, fill: &'static str) -> Node {
  Node {
    title: title.into(),
    sub: sub.into(),
    fill,
  }
}

/// A vertical TikZ-like chain. `skips` are residual spans (first, last node index);
/// `boxes` are repeated spans (first, last, times).
#[component]
fn Chain(
  nodes: Vec<Node>,
  skips: Vec<(usize, usize)>,
  boxes: Vec<(usize, usize, usize)>,
) -> Element {
  const STEP: usize = 72;
  let top = |i: usize| 14 + i * STEP;
  let height = top(nodes.len()) - 12;
  let rects: Vec<_> = nodes
    .into_iter()
    .enumerate()
    .map(|(i, node)| (top(i), i > 0, node))
    .collect();
  let skips: Vec<_> = skips
    .iter()
    .map(|&(a, b)| {
      let (y0, y1) = (top(a) - 12, top(b) + 58);
      (format!("M150 {y0} H276 V{y1} H161"), y1)
    })
    .collect();
  let boxes: Vec<_> = boxes
    .iter()
    .map(|&(a, b, k)| (top(a) - 10, top(b) - top(a) + 60, k))
    .collect();

  rsx! {
    svg { view_box: "0 0 300 {height}", width: "300", height: "{height}",
      defs {
        marker { id: "tip", view_box: "0 0 10 10", ref_x: "9", ref_y: "5", marker_width: "7", marker_height: "7", orient: "auto-start-reverse",
          path { d: "M0 0 L10 5 L0 10 L3 5 Z", fill: "#000" }
        }
      }
      for (y, h, k) in boxes {
        rect { x: "8", y: "{y}", width: "254", height: "{h}", fill: "none", stroke: "#000", stroke_dasharray: "5 3" }
        text { x: "12", y: "{y + h / 2}", font_size: "13", font_style: "italic", "×{k}" }
      }
      for (y, arrow, node) in rects {
        if arrow {
          line { x1: "150", y1: "{y - 32}", x2: "150", y2: "{y}", stroke: "#000", marker_end: "url(#tip)" }
        }
        rect { x: "40", y: "{y}", width: "220", height: "40", rx: "4", fill: "{node.fill}", stroke: "#000" }
        text { x: "150", y: "{y + 17}", text_anchor: "middle", font_size: "13", "{node.title}" }
        text { x: "150", y: "{y + 32}", text_anchor: "middle", font_size: "10", font_style: "italic", "{node.sub}" }
      }
      for (d, y) in skips {
        path { d: "{d}", fill: "none", stroke: "#000", marker_end: "url(#tip)" }
        circle { cx: "150", cy: "{y}", r: "10", fill: "#fff", stroke: "#000" }
        path { d: "M144 {y} H156 M150 {y - 6} V{y + 6}", stroke: "#000" }
      }
    }
  }
}

/// Groups of (layer kinds, repeats), and the pooling rule.
fn preset(name: &str) -> (Vec<(Vec<&'static str>, usize)>, &'static str) {
  let one = |k, r| (vec![k], r);
  let pair = |k| vec![(vec![k, "swiglu"], 3)];
  let layers = match name {
    "cnn" => vec![one("conv5", 1), one("conv3", 1)],
    "transformer" => vec![one("attn", 4)],
    "tlob" => vec![one("bin", 1), (vec!["attn", "feature"], 2)],
    "mamba" | "mamba-last" => vec![one("mamba", 4)],
    "bimamba" => vec![one("bimamba", 4)],
    "hybrid" => vec![(vec!["mamba", "mamba", "attn"], 2)],
    "mamba2" => vec![one("mamba2", 4)],
    "mamba3" | "mamba3-last" => pair("mamba3"),
    "mamba3-mimo" => pair("mimo"),
    "bimamba3" => pair("bimamba3"),
    _ => vec![],
  };
  let pool = if name.ends_with("-last") {
    "last"
  } else {
    "mean + max"
  };
  (layers, pool)
}

fn label(kind: &str) -> Node {
  match kind {
    "conv5" => n("Conv1d, k = 5", "ReLU", BLUE),
    "conv3" => n("Conv1d, k = 3", "ReLU", BLUE),
    "attn" => n("Temporal attention", "4 heads, tokens = steps", RED),
    "feature" => n("Feature attention", "4 heads, tokens = channels", RED),
    "bin" => n("Bilinear norm (BiN)", "over time and features", GRAY),
    "mamba" => n("Mamba", "selective scan", GREEN),
    "bimamba" => n("Bidirectional Mamba", "forward + backward", GREEN),
    "mamba2" => n("Mamba-2 (SSD)", "4 heads, chunk 64", GREEN),
    "mamba3" => n("Mamba-3", "trapezoidal, RoPE, rank 1", GREEN),
    "mimo" => n("Mamba-3 MIMO", "trapezoidal, RoPE, rank 4", GREEN),
    "bimamba3" => n("Bidirectional Mamba-3", "forward + backward", GREEN),
    _ => n("SwiGLU", "gated MLP, 2× width", YELLOW),
  }
}

/// Inside one block: nodes and residual spans.
fn detail(kind: &str) -> (Vec<Node>, Vec<(usize, usize)>) {
  let norm = || n("LayerNorm", "", GRAY);
  let proj = || n("Linear out", "", BLUE);
  let attn = |sub: &str| {
    let v = vec![
      norm(),
      n("Multi-head attention", sub, RED),
      norm(),
      n("MLP", "GELU, 2× width", YELLOW),
    ];
    (v, vec![(0, 1), (2, 3)])
  };
  let ssm = |input: &str, scan: &str, sub: &str, gate: &str| {
    let v = vec![
      norm(),
      n("Linear in", input, BLUE),
      n(scan, sub, GREEN),
      n("Gate", gate, YELLOW),
      proj(),
    ];
    (v, vec![(0, 4)])
  };
  match kind {
    "conv5" | "conv3" => (
      vec![n("Conv1d", "same padding", BLUE), n("ReLU", "", YELLOW)],
      vec![],
    ),
    "attn" => attn("softmax(QKᵀ/√d) V over time"),
    "feature" => attn("across channels, dim 32"),
    "bin" => (
      vec![
        n("Standardise", "over time ‖ over features", GRAY),
        n("Weighted sum", "learned scale, shift, mix", YELLOW),
      ],
      vec![],
    ),
    "mamba" | "bimamba" => ssm(
      "x, z; depthwise conv + SiLU on x",
      "Selective scan",
      "Δ, B, C from x",
      "⊙ SiLU(z)",
    ),
    "mamba2" => ssm(
      "x, z; causal conv on x",
      "SSD scan",
      "Y = (L ⊙ CBᵀ)X",
      "⊙ SiLU(z), RMSNorm",
    ),
    "mamba3" | "bimamba3" => ssm(
      "x, z, B, C, Δ, A, λ, θ",
      "Trapezoidal SSM",
      "complex state (RoPE)",
      "⊙ SiLU(z)",
    ),
    "mimo" => ssm(
      "x, z, B, C, Δ, A, λ, θ",
      "MIMO trapezoidal SSM",
      "rank 4, complex state",
      "⊙ SiLU(z)",
    ),
    _ => (
      vec![norm(), n("SiLU(W₁y) ⊙ W₃y", "", YELLOW), n("W₂", "", BLUE)],
      vec![(0, 2)],
    ),
  }
}

#[component]
pub fn ArchDiagram(arch: String, objective: String, window: u32) -> Element {
  let (groups, pool) = preset(&arch);
  let event = objective == "event";
  let tlob = arch == "tlob";
  let width = if tlob { 76 } else { 64 };
  let causal = groups
    .iter()
    .flat_map(|g| &g.0)
    .all(|k| matches!(*k, "mamba2" | "mamba3" | "mimo" | "swiglu"));
  if event && !causal {
    return rsx! { p { "{arch} is not causal. The event objective needs mamba2, mamba3 or mamba3-mimo presets." } };
  }

  let mut nodes = if event {
    vec![
      n("Events", "7 token fields + book context", GRAY),
      n("Embeddings + Linear", "summed, d = 64", BLUE),
    ]
  } else {
    let k = if arch == "cnn" { 5 } else { 1 };
    let stem = if tlob {
      n("Identity stem", "raw features", GRAY)
    } else {
      n(format!("Conv1d stem, k = {k}"), "76 → 64", BLUE)
    };
    vec![
      n(
        "Window",
        format!("(75 features + mask) × {window} steps"),
        GRAY,
      ),
      stem,
    ]
  };
  if !event && groups.iter().any(|g| g.0.contains(&"attn")) {
    nodes.push(n("+ positional encoding", "sinusoidal", GRAY));
  }

  let mut boxes = vec![];
  let mut kinds: Vec<&str> = vec![];
  for (layers, times) in &groups {
    let first = nodes.len();
    for &k in layers {
      nodes.push(label(k));
      if !kinds.contains(&k) {
        kinds.push(k);
      }
    }
    if *times > 1 {
      boxes.push((first, nodes.len() - 1, *times));
    }
  }

  if event {
    nodes.push(n("LayerNorm", "state hₜ", GRAY));
    nodes.push(n("Factorised heads", "next event, field by field", RED));
  } else {
    let pooled = if pool == "last" { width } else { 2 * width };
    match objective.as_str() {
      "masked" => nodes.push(n(
        "Conv1d decoder, k = 1",
        "rebuild 75 features at masked steps",
        RED,
      )),
      "jepa" => nodes.push(n("Predictor", "2 attention blocks; EMA target", RED)),
      _ => {
        nodes.push(n(format!("Pool: {pool}"), format!("{pooled} values"), GRAY));
        nodes.push(n("Linear + ReLU", "embedding, 64", BLUE));
        nodes.push(n("Heads", "direction (3) and move", RED));
      }
    }
  }
  let details: Vec<_> = kinds.iter().map(|k| (label(k).title, detail(k))).collect();

  rsx! {
    figure { style: "margin:0;padding:12px;background:#fff;color:#000;font-family:'Latin Modern Roman','CMU Serif',serif;overflow-x:auto;",
      div { style: "display:flex;flex-wrap:wrap;align-items:flex-start;gap:16px;fill:#000;",
        div { style: "text-align:center;",
          strong { "{arch}" }
          div { Chain { nodes, skips: vec![], boxes } }
        }
        for (title, (nodes, skips)) in details {
          div { key: "{title}", style: "text-align:center;",
            span { "Inside: {title}" }
            div { Chain { nodes, skips, boxes: vec![] } }
          }
        }
      }
    }
  }
}
