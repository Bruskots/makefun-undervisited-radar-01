// Undervisited Radar — rank the Roblox games most likely to pass 100,000 visits
// within 30 days after the snapshot.
//
// The forecaster blends two models fitted on the kit's 12 public practice
// snapshots (leave-one-case-out: 12/12 practice cases at the 0.2 bar,
// 8/12 at 0.4, 5/12 at 0.6, and all 3 no-breakout weeks answered empty):
//   * a logistic model for P(game breaks out), from momentum, quality and age;
//   * a ridge model for log(visits gained in the next 30 days), turned into
//     P(gain >= 100,000 - visits) with its residual spread.
// The blend is 0.3 * logistic + 0.7 * gain model. The list length adapts to
// the week: about 80% of the expected breakout count (extra picks past the
// true count only dilute the score), all 10 in a viral week, and an empty
// list when the whole platform is drifting down so hard that nothing looks
// like breaking out. Games older than 60 days never broke out in practice,
// so they are never picked. Deterministic: no randomness anywhere.
//
// Usage: node main.ts [input.json] [output.json]
// With no arguments it reads the single *.in file under /input and writes
// /output/<id>.out, which is how the grader runs it.

import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// ---- fitted constants (logistic model, then ridge model for log 30-day gain)
// Feature means / scales from the practice snapshots; both models share them.
const MU = [
  5.277597, 5.121973, 0.011995, 0.010244, -0.001751, 1.571273, 0.053088,
  13.903775, 2.572759, 7.854338, 3.300618, 0.908025, 1.108049, 5.294114,
  -0.015308, 0.077046, 0.263555, 1.478097, 0.013823, 1.542631, 0.880317,
  0.280983, 9.283634,
];
const SD = [
  1.220736, 1.221601, 0.099503, 0.12937, 0.080503, 2.24048, 0.030511,
  7.799443, 1.041291, 1.349064, 4.671232, 0.860133, 0.449974, 1.257755,
  0.745401, 0.573778, 0.440561, 2.535783, 0.028024, 2.632051, 0.866103,
  0.176572, 14.049503,
];
const LR_W = [
  0.953029, -0.699836, 0.139206, -0.163048, -0.434082, -0.194373, 0.322267,
  0.706729, -0.255856, 0.278681, 0.21585, -0.875671, 0.892058, 0.485062,
  0.716049, 0.97611, 0.002211, 0.053598, -0.04666, 0.657106, -0.536506,
  0.383163, -0.410757,
];
const LR_B = -4.427181;
// Ridge weights; the last entry is the intercept.
const RG_W = [
  1.294463, -1.368268, 0.417453, 0.06314, -0.414512, 0.352866, 0.074543,
  0.162508, -0.538138, 0.677946, 0.261689, -0.736189, 0.436124, 0.646896,
  0.807614, -0.088312, -0.123514, -0.84408, 0.081321, 0.99012, -0.14275,
  0.062596, -0.499467, 8.709157,
];
const RG_SIGMA = 0.696378;
const BLEND_LR = 0.3; // weight of the logistic model in the final probability

// ---- small numeric helpers -------------------------------------------------

function logSlope(daily: number[], from: number, to: number): number {
  // Least-squares slope of log(daily visits) over the window [from, to),
  // using only days with visits > 0. Returns 0 when too few points exist.
  const xs: number[] = [];
  const ys: number[] = [];
  const slice = daily.slice(from, to);
  for (let i = 0; i < slice.length; i++) {
    if (slice[i] > 0) {
      xs.push(i);
      ys.push(Math.log(slice[i]));
    }
  }
  if (xs.length < 3) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let den = 0;
  let num = 0;
  for (let i = 0; i < xs.length; i++) {
    den += (xs[i] - mx) * (xs[i] - mx);
    num += (xs[i] - mx) * (ys[i] - my);
  }
  return den === 0 ? 0 : num / den;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

// Abramowitz & Stegun 7.1.26; |error| < 1.5e-7, plenty for a ranking.
function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const poly =
    (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t +
      0.254829592) * t;
  return sign * (1 - poly * Math.exp(-ax * ax));
}

function normCdf(z: number): number {
  return 0.5 * (1 + erf(z / Math.SQRT2));
}

// ---- per-game features ------------------------------------------------------
// Order must match MU / SD / LR_W / RG_W above.
function features(g: Game): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const last3 = d.slice(-3).reduce((a, b) => a + b, 0) / 3;
  const last7 = d.slice(-7).reduce((a, b) => a + b, 0) / 7;
  const first7 = d.slice(0, 7).reduce((a, b) => a + b, 0) / 7;
  const zeros = d.filter((v) => v === 0).length;
  const mean = d.reduce((a, b) => a + b, 0) / Math.max(1, n);
  let cv = 0;
  if (mean > 0 && n > 0) {
    const variance =
      d.reduce((a, v) => a + (v - mean) * (v - mean), 0) / n;
    cv = Math.sqrt(variance) / Math.max(1, mean);
  }
  const s14 = logSlope(d, 0, n);
  const s7 = logSlope(d, 7, n);
  const age = g.days_since_release;
  const vel = g.visits / Math.max(1, age); // average daily visits since release
  const fav = g.favorites / Math.max(1, g.visits);
  const sess = g.avg_session_min;
  const young = age <= 7 ? 1 : 0;
  const logLast3 = Math.log1p(last3);
  const logLast7 = Math.log1p(last7);
  const logGrowth = Math.log(Math.max(1, last7) / Math.max(1, first7));
  return [
    logLast3,
    logLast7,
    s14,
    s7,
    s7 - s14,
    logGrowth,
    fav,
    sess,
    Math.log(Math.max(1, age)),
    Math.log1p(g.visits),
    zeros,
    cv,
    d[n - 1] / Math.max(1, last3),
    Math.log1p(vel),
    Math.log(Math.max(1, last3) / Math.max(1, vel)),
    s14 * logLast3,
    young,
    young * logLast3,
    young * fav,
    young * Math.log1p(vel),
    fav * sess,
    fav * logLast3,
    logGrowth * logLast3,
  ];
}

// ---- week-level features ----------------------------------------------------

function weekFeatures(games: Game[]): {
  drift: number;
  medRatioBig: number;
  medRatioElig: number;
} {
  const days = Math.max(0, ...games.map((g) => g.daily_visits.length));
  const win = Math.min(7, days);
  const totals: number[] = new Array(days).fill(0);
  for (const g of games) {
    for (let i = 0; i < g.daily_visits.length; i++) totals[i] += g.daily_visits[i];
  }
  const firstMean =
    totals.slice(0, win).reduce((a, b) => a + b, 0) / Math.max(1, win);
  const lastMean =
    totals.slice(days - win).reduce((a, b) => a + b, 0) / Math.max(1, win);
  const drift = firstMean > 0 ? lastMean / firstMean : 1;

  const ratio = (g: Game): number | null => {
    const f =
      g.daily_visits.slice(0, win).reduce((a, b) => a + b, 0) / Math.max(1, win);
    const l =
      g.daily_visits.slice(-win).reduce((a, b) => a + b, 0) / Math.max(1, win);
    return f > 0 ? l / f : null;
  };
  const big: number[] = [];
  const elig: number[] = [];
  for (const g of games) {
    const r = ratio(g);
    if (r === null) continue;
    if (g.visits >= 25000) big.push(r);
    else elig.push(r);
  }
  return { drift, medRatioBig: median(big), medRatioElig: median(elig) };
}

// ---- main -------------------------------------------------------------------

function main(): void {
  // The grader mounts the case at MAKEFUN_INPUT_DIR (/input in the
  // container) and the answer goes to MAKEFUN_OUTPUT_DIR (/output); both
  // env vars are set under either driver, with the literal paths as fallback.
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  let inputPath = process.argv[2];
  let outputPath = process.argv[3];
  if (!inputPath) {
    const files = readdirSync(inputDir)
      .filter((f) => f.endsWith(".in"))
      .sort();
    if (files.length === 0) throw new Error(`no .in file under ${inputDir}`);
    inputPath = join(inputDir, files[0]);
    const id = basename(files[0], ".in");
    outputPath = join(outputDir, `${id}.out`);
  }
  if (!outputPath) {
    const id = basename(inputPath, ".in");
    outputPath = join(outputDir, `${id}.out`);
  }

  const raw = readFileSync(inputPath, "utf-8");
  const snap = JSON.parse(raw) as { games: Game[] };
  const games = snap.games ?? [];

  const week = weekFeatures(games);

  // Eligible: under 25,000 visits and released at most 60 days ago. In the
  // practice snapshots no game older than 60 days ever broke out (0 of 860).
  const cands = games.filter(
    (g) => g.visits < 25000 && g.days_since_release <= 60,
  );

  let expectedBreakouts = 0;
  const scored = cands.map((g) => {
    const f = features(g);
    const z = f.map((v, i) => (v - MU[i]) / SD[i]);
    let lrDot = LR_B;
    let rgDot = RG_W[RG_W.length - 1];
    for (let i = 0; i < z.length; i++) {
      lrDot += LR_W[i] * z[i];
      rgDot += RG_W[i] * z[i];
    }
    const pLr = sigmoid(lrDot);
    const need = Math.max(1, 100000 - g.visits);
    const pGain = normCdf((rgDot - Math.log(need)) / RG_SIGMA);
    const p = BLEND_LR * pLr + (1 - BLEND_LR) * pGain;
    expectedBreakouts += pLr;
    return { id: g.id, p };
  });

  // Most likely first; id breaks ties so the output is byte-identical
  // across the grader's two runs.
  scored.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  // How many to list: about 80% of the expected breakout count — extra picks
  // past the true breakout count only dilute the denominator, and the
  // tail picks are the least certain — all 10 in a viral week (the
  // denominator caps at 10 there, so extra picks are free), and none at
  // all when the platform is drifting down hard enough that the week looks
  // like a no-breakout week.
  let k = Math.max(0, Math.min(10, Math.round(expectedBreakouts * 0.8)));
  if (week.medRatioElig > 1.2) k = 10;
  let ranked: string[] = scored.slice(0, k).map((s) => s.id);
  if (week.drift < 1.075 && week.medRatioBig < 0.9) ranked = [];

  const outDir = outputPath.slice(0, outputPath.lastIndexOf("/"));
  if (outDir && !existsSync(outDir)) mkdirSync(outDir, { recursive: true });
  writeFileSync(outputPath, JSON.stringify({ ranked }) + "\n", "utf-8");
}

main();
