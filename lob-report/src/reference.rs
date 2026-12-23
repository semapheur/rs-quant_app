//! Reference ranges for the checks. These are HEURISTIC bands drawn from the
//! empirical market-microstructure literature (typical equity and futures behaviour
//! at 1 s resolution), not calibrated targets. Once real L3 data is available,
//! replace them with ranges measured on that data.

pub struct Ref {
  pub key: &'static str,
  pub label: &'static str,
  pub lo: f64,
  pub hi: f64,
  pub note: &'static str,
}

const INF: f64 = f64::INFINITY;

pub const REFS: &[Ref] = &[
  Ref {
    key: "ret_kurtosis",
    label: "Heavy tails: excess kurtosis",
    lo: 1.0,
    hi: INF,
    note: "normal = 0; real returns are far higher",
  },
  Ref {
    key: "hill_alpha",
    label: "Tail index (Hill, top 5%)",
    lo: 2.0,
    hi: 5.0,
    note: "real markets sit near 3; tick-discretised, so indicative",
  },
  Ref {
    key: "acf_ret_lag1",
    label: "Return autocorrelation, lag 1",
    lo: -0.35,
    hi: 0.10,
    note: "about zero; mildly negative from bid-ask bounce",
  },
  Ref {
    key: "acf_ret_outside",
    label: "Return ACF lags outside 95% band",
    lo: 0.0,
    hi: 0.25,
    note: "share of lags; 5% expected by chance",
  },
  Ref {
    key: "acf_abs_mean1_5",
    label: "Volatility clustering: |return| ACF, lags 1-5",
    lo: 0.05,
    hi: 1.0,
    note: "positive and slowly decaying",
  },
  Ref {
    key: "flow_acf_lag1",
    label: "Order-sign autocorrelation, lag 1",
    lo: 0.10,
    hi: 0.80,
    note: "buys follow buys",
  },
  Ref {
    key: "flow_memory_lags",
    label: "Order-sign memory (lags above noise)",
    lo: 20.0,
    hi: INF,
    note: "real flow stays correlated for hundreds of orders",
  },
  Ref {
    key: "flow_gamma",
    label: "Order-sign decay exponent (power law)",
    lo: 0.1,
    hi: 0.7,
    note: "acf ~ k^-gamma; real markets about 0.2-0.6",
  },
  Ref {
    key: "impact_exponent",
    label: "Aggregate (windowed) impact",
    lo: 0.3,
    hi: 0.7,
    note: "square-root law: about 0.5",
  },
  Ref {
    key: "corr_absret_volume",
    label: "Volume and |return| correlation",
    lo: 0.2,
    hi: 1.0,
    note: "active periods are volatile periods",
  },
  Ref {
    key: "order_to_trade",
    label: "Order-to-trade ratio",
    lo: 5.0,
    hi: INF,
    note: "adds plus cancels per trade; real markets are high",
  },
];

/// Scalars reported without a pass/fail band.
pub const EXTRAS: &[(&str, &str)] = &[
  ("trade_rate", "Trades per second"),
  ("event_rate", "Book events per second"),
  ("mean_trade_size", "Mean trade size"),
  ("buy_frac", "Share of buyer-initiated trades"),
  ("cancel_per_add", "Cancels per add"),
  (
    "ret_std_per_sqrt_s",
    "Return volatility (ticks per sqrt second)",
  ),
  ("spread_mean", "Mean spread (ticks)"),
  ("spread_median", "Median spread (ticks)"),
  ("spread_p95", "95th percentile spread (ticks)"),
  ("spread_one_tick_frac", "Share of time at a 1-tick spread"),
  ("spread_halflife_s", "Spread mean-reversion half-life (s)"),
  ("queue_orders_mean", "Orders in the touch queue (mean)"),
  ("queue_orders_p95", "Orders in the touch queue (95th pct)"),
  ("queue_qty_mean", "Quantity in the touch queue (mean)"),
  ("shape_touch_vs_peak", "Book depth at touch vs its peak"),
  ("shape_peak_ticks", "Ticks from touch where depth peaks"),
  ("empty_side_frac", "Share of time a side was empty"),
  ("ordering_increment", "Event-ordering increment"),
];
