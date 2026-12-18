#!/usr/bin/env python3
"""Build the interactive rating-vs-size chart from pairwise pipeline outputs.

Usage:
    python build_chart.py
    python build_chart.py --out site/index.html
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _models_list(models_doc):
    if isinstance(models_doc, dict):
        return models_doc.get("models", [])
    return models_doc


def build(input_path: Path, validation_path: Path, models_path: Path) -> tuple[str, int]:
    """Return ``(html, n_models)`` for the given pipeline artifacts."""
    with validation_path.open(encoding="utf-8") as handle:
        validation = json.load(handle)
    n_benchmarks = int(validation["n_benchmarks"])
    n_matches = int(validation["n_matches"])

    with models_path.open(encoding="utf-8") as handle:
        models_doc = json.load(handle)
    by_id = {m["model_id"]: m for m in _models_list(models_doc) if m.get("model_id")}

    with input_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda r: int(r["rank"]))
    if not rows:
        raise ValueError(f"{input_path} contains no rated models")

    names = [r["display_name"] for r in rows]
    model_ids = [r["model_id"] for r in rows]
    params = [float(r["param_count_b"]) for r in rows]
    ratings = [float(r["rating"]) for r in rows]
    ci_low = [float(r["ci_low"]) for r in rows]
    ci_high = [float(r["ci_high"]) for r in rows]
    n_matches_arr = [int(r["n_matches"]) for r in rows]
    wins = [int(r["wins"]) for r in rows]
    losses = [int(r["losses"]) for r in rows]
    ties = [int(r["ties"]) for r in rows]
    match_pct = [
        round((w + 0.5 * t) / n * 100.0, 2) if n else 0.0
        for w, t, n in zip(wins, ties, n_matches_arr)
    ]
    n_observed = [round(float(r["coverage"]) * n_benchmarks) for r in rows]
    max_obs = max(n_observed) if n_observed else 1
    sizes = [round(9 + 13 * math.sqrt(n / max_obs), 2) for n in n_observed]

    kv_kib = []
    native_ctx = []
    ref_ctx = []
    gib_at_ref = []
    for mid in model_ids:
        kv = (by_id.get(mid, {}).get("kv_cache") or {})
        ref = int(kv.get("ref_ctx") or 0)
        gib = float(kv.get("gib_at_ref_ctx") or 0.0)
        nat = int(kv.get("native_ctx") or ref or 0)
        # Average KV cache per token at the reference context, in KiB/token.
        per_token = (gib * 1024.0 * 1024.0 / ref) if ref else 0.0
        kv_kib.append(round(per_token, 4))
        native_ctx.append(nat)
        ref_ctx.append(ref)
        gib_at_ref.append(gib)

    payload = {
        "names": names,
        "model_ids": model_ids,
        "params": params,
        "ratings": ratings,
        "sizes": sizes,
        "match_pct": match_pct,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_matches": n_matches_arr,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "n_observed": n_observed,
        "kv_kib": kv_kib,
        "native_ctx": native_ctx,
        "ref_ctx": ref_ctx,
        "gib_at_ref": gib_at_ref,
        "n_benchmarks": n_benchmarks,
        "n_models": len(rows),
        "n_total_matches": n_matches,
    }
    payload_json = json.dumps(payload, ensure_ascii=False)

    html = r"""<!DOCTYPE html>
    <html lang="en">
    <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Tiny Model Leaderboard — Pairwise Rating vs. Model Size and Memory</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>
      :root { color-scheme: light; }
      * { box-sizing: border-box; }
      body {
        margin: 0;
        padding: 28px 24px 36px;
        background: #f8fafc;
        color: #0f172a;
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      }
      .wrap { max-width: 1360px; margin: 0 auto; }
      h1 { margin: 0 0 4px; font-size: 24px; font-weight: 700; letter-spacing: -0.02em; }
      .section { margin-top: 34px; }
      .section h2 { margin: 0 0 4px; font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }
      .subtitle { margin: 0 0 16px; color: #64748b; font-size: 13px; }
      .toolbar { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }
      .toolbar button {
        appearance: none;
        border: 1px solid #cbd5e1;
        background: #ffffff;
        color: #334155;
        border-radius: 999px;
        padding: 6px 12px;
        font-size: 12px;
        font-weight: 600;
        cursor: pointer;
        transition: background .15s, border-color .15s, color .15s;
      }
      .toolbar button:hover { border-color: #94a3b8; background: #f1f5f9; }
      .toolbar button.active { background: #1e3a8a; border-color: #1e3a8a; color: #ffffff; }
      .controls {
        display: flex;
        gap: 22px;
        flex-wrap: wrap;
        align-items: center;
        margin: 0 0 10px;
        padding: 12px 14px;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
      }
      .control { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 12px; color: #334155; font-weight: 600; }
      .control input[type=range] { width: min(520px, 52vw); accent-color: #1e3a8a; cursor: pointer; }
      .control input[type=number] {
        width: 86px;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 6px 8px;
        font-size: 12px;
        font-weight: 600;
        color: #334155;
        background: #ffffff;
        font-variant-numeric: tabular-nums;
      }
      .control input[type=number]:focus { outline: 2px solid #bfdbfe; border-color: #1e3a8a; }
      .control select {
        appearance: none;
        border: 1px solid #cbd5e1;
        background: #ffffff;
        color: #334155;
        border-radius: 8px;
        padding: 6px 10px;
        font-size: 12px;
        font-weight: 600;
        cursor: pointer;
      }
      .control b { font-variant-numeric: tabular-nums; color: #1e3a8a; min-width: 96px; }
      .card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
        padding: 8px 8px 4px;
      }
      #chart, #chart-memory { width: 100%; height: 760px; }
      .caption { margin: 10px 4px 0; color: #64748b; font-size: 12px; line-height: 1.55; }
      @media (max-width: 700px) {
        body { padding: 16px 10px 24px; }
        #chart, #chart-memory { height: 620px; }
        .control input[type=range] { width: 100%; }
      }
    </style>
    </head>
    <body>
    <div class="wrap">
      <h1>Tiny Model Leaderboard — pairwise Elo rating vs. model size</h1>
      <p class="subtitle" id="subtitle"></p>
      <div class="toolbar">
        <button id="btn-log" class="active" type="button">Log x-axis</button>
        <button id="btn-linear" type="button">Linear x-axis</button>
        <button id="btn-labels" class="active" type="button">Labels on</button>
      </div>
      <div class="card">
        <div id="chart"></div>
      </div>
      <p class="caption">
        Rating is centered at 1500; 400 points corresponds to 10:1 odds. Bubble size reflects the number of
        retained benchmarks a model reports and color shows match score percentage (win = 1, tie = 0.5).
        The dashed staircase is the best-so-far frontier: it steps up whenever a model with more parameters
        beats every smaller model. Hover any point for its record, 95% bootstrap CI, and model ID.
      </p>

      <div class="section">
        <h2>Rating vs. memory footprint</h2>
        <p class="subtitle" id="mem-subtitle"></p>
        <div class="controls">
          <label class="control" for="ctx-slider">
            Context
            <input type="range" id="ctx-slider" min="0" max="1048576" step="4096" value="131072">
            <input type="number" id="ctx-input" min="0" step="any" value="128" inputmode="decimal" aria-label="Context length in K tokens (1024 tokens per K)">
            K tokens
            <b id="ctx-value">128K</b>
          </label>
          <label class="control" for="vram-slider">
            VRAM budget
            <input type="range" id="vram-slider" min="0" max="1000" step="0.01" value="1000">
            <input type="number" id="vram-input" min="0" step="any" value="1000" inputmode="decimal" aria-label="VRAM budget in GB">
            GB
            <b id="vram-value">all models</b>
          </label>
          <label class="control" for="bits-select">
            Weight precision
            <select id="bits-select">
              <option value="1">1 bit</option>
              <option value="2">2 bits</option>
              <option value="3">3 bits</option>
              <option value="4">4 bits</option>
              <option value="5">5 bits</option>
              <option value="6">6 bits</option>
              <option value="7">7 bits</option>
              <option value="8" selected>8 bits (1 byte)</option>
              <option value="16">16 bits</option>
            </select>
          </label>
          <label class="control" for="k-select">
            K cache precision
            <select id="k-select">
              <option value="bf16" selected>bf16 (16-bit)</option>
              <option value="f16">f16 (16-bit)</option>
              <option value="q8_0">q8_0 (~8.5-bit)</option>
              <option value="q5_1">q5_1 (~6-bit)</option>
              <option value="q5_0">q5_0 (~5.5-bit)</option>
              <option value="q4_1">q4_1 (~5-bit)</option>
              <option value="q4_0">q4_0 (~4.5-bit)</option>
              <option value="iq4_nl">iq4_nl (~4.5-bit)</option>
              <option value="f8_e4m3">f8_e4m3 (8-bit float)</option>
              <option value="f32">f32 (32-bit)</option>
            </select>
          </label>
          <label class="control" for="v-select">
            V cache precision
            <select id="v-select">
              <option value="bf16" selected>bf16 (16-bit)</option>
              <option value="f16">f16 (16-bit)</option>
              <option value="q8_0">q8_0 (~8.5-bit)</option>
              <option value="q5_1">q5_1 (~6-bit)</option>
              <option value="q5_0">q5_0 (~5.5-bit)</option>
              <option value="q4_1">q4_1 (~5-bit)</option>
              <option value="q4_0">q4_0 (~4.5-bit)</option>
              <option value="iq4_nl">iq4_nl (~4.5-bit)</option>
              <option value="f8_e4m3">f8_e4m3 (8-bit float)</option>
              <option value="f32">f32 (32-bit)</option>
            </select>
          </label>
        </div>
        <div class="card">
          <div id="chart-memory"></div>
        </div>
        <p class="caption">
          Total memory = weight memory + KV cache. Weights use the selected precision (8 bits = 1 byte per
          parameter). KV cache uses each model's reported BF16 rate, averaged over its reference context and
          capped at its native context, scaled by the selected K and V cache types' approximate bytes per element.
          Current llama.cpp supports f32, f16, bf16, f8_e4m3, q8_0, q5_1, q5_0, q4_1, q4_0, and iq4_nl for
          --cache-type-k and --cache-type-v, and K/V can be chosen independently. Backend support and quality
          vary, and some backends require Flash Attention for quantized KV. 1 GB = 10<sup>9</sup> bytes.
          The context slider and VRAM budget slider each have a numeric field for precise values; context is entered
          in K tokens, so 32 means 32K = 32,768 tokens. The VRAM budget hides models whose estimated footprint
          exceeds the selected budget and sets the chart's x-axis limit. The dashed staircase is the best-so-far
          frontier at the selected context and precisions: it steps up whenever a model with a smaller footprint
          beats every model before it.
        </p>
      </div>
      <p class="caption">
        Benchmark data from <a href="https://tinyleague.org" target="_blank" rel="noopener">Tiny League</a>,
        licensed CC BY 4.0; flattened and re-ranked here with pairwise Bradley–Terry ratings. This independent
        project is not affiliated with Tiny League. Source: <a href="https://github.com/nunodonato/tinyleague" target="_blank" rel="noopener">nunodonato/tinyleague</a>.
      </p>
    </div>
    <script>
    const DATA = __PAYLOAD__;

    const chart = document.getElementById('chart');
    const chartMemory = document.getElementById('chart-memory');
    const ctxSlider = document.getElementById('ctx-slider');
    const ctxInput = document.getElementById('ctx-input');
    const ctxValue = document.getElementById('ctx-value');
    const vramSlider = document.getElementById('vram-slider');
    const vramInput = document.getElementById('vram-input');
    const vramValue = document.getElementById('vram-value');
    const bitsSelect = document.getElementById('bits-select');
    const kSelect = document.getElementById('k-select');
    const vSelect = document.getElementById('v-select');

    document.getElementById('subtitle').textContent =
      DATA.n_models + ' models · ' + DATA.n_benchmarks + ' benchmarks · ' +
      DATA.n_total_matches.toLocaleString() + ' head-to-head matches · dashed line = best-so-far frontier';

    const baseFont = {
      family: 'Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif',
      color: '#0f172a'
    };

    function markerStyle(indices) {
      return {
        size: indices ? indices.map(function (i) { return DATA.sizes[i]; }) : DATA.sizes,
        color: indices ? indices.map(function (i) { return DATA.match_pct[i]; }) : DATA.match_pct,
        colorscale: [
          [0.0, '#bfdbfe'],
          [0.35, '#60a5fa'],
          [0.7, '#2563eb'],
          [1.0, '#1e3a8a']
        ],
        cmin: 0,
        cmax: 100,
        line: { width: 1, color: '#ffffff' },
        opacity: 0.95,
        colorbar: {
          title: { text: 'Match score<br>(%)', side: 'right' },
          thickness: 14,
          len: 0.66,
          tickvals: [0, 25, 50, 75, 100],
          outlinewidth: 0
        }
      };
    }

    function frontierStep(x, y) {
      const order = x.map(function (_, i) { return i; }).sort(function (a, b) {
        return x[a] - x[b] || y[b] - y[a];
      });
      const keep = [];
      let best = -Infinity;
      order.forEach(function (i) {
        if (y[i] > best) {
          best = y[i];
          keep.push(i);
        }
      });
      const sx = [];
      const sy = [];
      keep.forEach(function (idx, n) {
        if (n === 0) {
          sx.push(x[idx]);
          sy.push(y[idx]);
        } else {
          sx.push(x[idx]);
          sy.push(sy[sy.length - 1]);
          sx.push(x[idx]);
          sy.push(y[idx]);
        }
      });
      if (keep.length) {
        sx.push(Math.max.apply(null, x));
        sy.push(sy[sy.length - 1]);
      }
      return { x: sx, y: sy };
    }

    function frontierTrace(x, y) {
      const step = frontierStep(x, y);
      return {
        type: 'scatter',
        mode: 'lines',
        name: 'Best-so-far frontier',
        x: step.x,
        y: step.y,
        line: { color: '#f97316', width: 2, dash: 'dash' },
        hoverinfo: 'skip'
      };
    }

    const logTicks = [2, 5, 10, 20, 50, 100, 200, 300];
    const logTickText = ['2B', '5B', '10B', '20B', '50B', '100B', '200B', '300B'];
    const linTicks = [0, 50, 100, 150, 200, 250, 300];
    const linTickText = ['0B', '50B', '100B', '150B', '200B', '250B', '300B'];

    const trace = {
      type: 'scatter',
      mode: 'markers+text',
      x: DATA.params,
      y: DATA.ratings,
      text: DATA.names,
      textposition: 'top center',
      textfont: { size: 9.5, color: '#334155' },
      cliponaxis: false,
      customdata: DATA.names.map(function (_, i) {
        return [
          DATA.ci_low[i], DATA.ci_high[i], DATA.n_matches[i],
          DATA.wins[i], DATA.losses[i], DATA.ties[i],
          DATA.match_pct[i], DATA.n_observed[i], DATA.names[i], DATA.model_ids[i]
        ];
      }),
      marker: markerStyle(),
      hovertemplate:
        '<b>%{customdata[8]}</b><br>' +
        '%{customdata[9]}<br>' +
        'Rating: %{y:.1f}<br>' +
        '95% CI: %{customdata[0]:.1f}–%{customdata[1]:.1f}<br>' +
        'Size: %{x:.1f}B params<br>' +
        'Record: %{customdata[2]} matches (%{customdata[3]}W–%{customdata[4]}L–%{customdata[5]}T)<br>' +
        'Match score: %{customdata[6]:.1f}%<br>' +
        'Coverage: %{customdata[7]} / ' + DATA.n_benchmarks + ' benchmarks' +
        '<extra></extra>'
    };

    const layout = {
      paper_bgcolor: '#ffffff',
      plot_bgcolor: '#ffffff',
      font: baseFont,
      margin: { l: 78, r: 96, t: 28, b: 76 },
      xaxis: {
        title: { text: 'Model size (billion parameters)', font: { size: 14 } },
        type: 'log',
        range: [Math.log10(1.25), Math.log10(420)],
        tickvals: logTicks,
        ticktext: logTickText,
        gridcolor: '#e2e8f0',
        zeroline: false,
        showline: true,
        linecolor: '#cbd5e1',
        ticks: 'outside',
        tickcolor: '#cbd5e1'
      },
      yaxis: {
        title: { text: 'Bradley–Terry Elo rating', font: { size: 14 } },
        range: [900, 2160],
        dtick: 100,
        gridcolor: '#e2e8f0',
        zeroline: false,
        showline: true,
        linecolor: '#cbd5e1',
        ticks: 'outside',
        tickcolor: '#cbd5e1'
      },
      shapes: [{
        type: 'line',
        xref: 'paper', x0: 0, x1: 1,
        yref: 'y', y0: 1500, y1: 1500,
        line: { color: '#94a3b8', width: 1, dash: 'dot' }
      }],
      annotations: [{
        xref: 'paper', x: 1, y: 1500,
        xanchor: 'right', yanchor: 'bottom',
        text: '1500 = league average',
        showarrow: false,
        font: { size: 10, color: '#64748b' }
      }],
      legend: {
        x: 0.01, y: 0.99,
        xanchor: 'left', yanchor: 'top',
        bgcolor: 'rgba(255, 255, 255, 0.75)',
        bordercolor: '#e2e8f0',
        borderwidth: 1,
        font: { size: 11 }
      },
      hoverlabel: {
        bgcolor: '#0f172a',
        bordercolor: '#0f172a',
        font: { color: '#ffffff', size: 12 }
      }
    };

    const config = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
      toImageButtonOptions: {
        format: 'png',
        filename: 'tiny-league-pairwise-rating-vs-params',
        width: 1400,
        height: 850,
        scale: 2
      }
    };

    Plotly.newPlot(chart, [trace, frontierTrace(DATA.params, DATA.ratings)], layout, config);

    document.getElementById('btn-log').addEventListener('click', function () {
      Plotly.relayout(chart, {
        'xaxis.type': 'log',
        'xaxis.range': [Math.log10(1.25), Math.log10(420)],
        'xaxis.tickvals': logTicks,
        'xaxis.ticktext': logTickText
      });
      document.getElementById('btn-log').classList.add('active');
      document.getElementById('btn-linear').classList.remove('active');
    });
    document.getElementById('btn-linear').addEventListener('click', function () {
      Plotly.relayout(chart, {
        'xaxis.type': 'linear',
        'xaxis.range': [0, 300],
        'xaxis.tickvals': linTicks,
        'xaxis.ticktext': linTickText
      });
      document.getElementById('btn-linear').classList.add('active');
      document.getElementById('btn-log').classList.remove('active');
    });
    document.getElementById('btn-labels').addEventListener('click', function () {
      const btn = this;
      const on = btn.classList.toggle('active');
      Plotly.restyle(chart, { mode: on ? 'markers+text' : 'markers' }, [0]);
      btn.textContent = on ? 'Labels on' : 'Labels off';
    });

    // ---- memory chart ----
    const MEM_TICKS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000];

    function fmtCtx(n) {
      if (n >= 1048576) {
        const v = n / 1048576;
        return (v % 1 === 0 ? v : v.toFixed(2)) + 'M';
      }
      if (n >= 1024) {
        const v = n / 1024;
        return (v % 1 === 0 ? v : v.toFixed(1)) + 'K';
      }
      return String(n);
    }

    function fmtBudget(v) {
      return String(Math.round(v * 1000) / 1000);
    }

    function fmtCtxK(tokens) {
      return String(Math.round(tokens / 1024 * 1000) / 1000);
    }

    function effectiveCtx(i, ctx) {
      return Math.min(ctx, DATA.native_ctx[i]);
    }

    // llama.cpp KV cache types. Bytes per element are derived from ggml block sizes
    // (e.g. q4_0 = 18 bytes per 32 values = 4.5 bits, q8_0 = 34/32 = 8.5 bits).
    const KV_TYPES = {
      f32:     { label: 'f32',     bytes: 4.0 },
      f16:     { label: 'f16',     bytes: 2.0 },
      bf16:    { label: 'bf16',    bytes: 2.0 },
      f8_e4m3: { label: 'f8_e4m3', bytes: 1.0 },
      q8_0:    { label: 'q8_0',    bytes: 34 / 32 },
      q5_1:    { label: 'q5_1',    bytes: 24 / 32 },
      q5_0:    { label: 'q5_0',    bytes: 22 / 32 },
      q4_1:    { label: 'q4_1',    bytes: 20 / 32 },
      q4_0:    { label: 'q4_0',    bytes: 18 / 32 },
      iq4_nl:  { label: 'iq4_nl',  bytes: 18 / 32 }
    };

    function kvTypeInfo(kvType) {
      return KV_TYPES[kvType] || KV_TYPES.bf16;
    }

    function kvScale(kType, vType) {
      // DATA.kv_kib already covers both K and V at BF16 (2 bytes each).
      return (kvTypeInfo(kType).bytes + kvTypeInfo(vType).bytes) / 4.0;
    }

    function memoryX(ctx, bits, kType, vType) {
      const scale = kvScale(kType, vType);
      return DATA.params.map(function (p, i) {
        const kv = effectiveCtx(i, ctx) * DATA.kv_kib[i] * scale * 1024 / 1e9;
        return p * bits / 8 + kv;
      });
    }

    function memoryTrace(x, ctx, bits, kType, vType, visible) {
      const scale = kvScale(kType, vType);
      const kvLabel = 'K ' + kvTypeInfo(kType).label + ', V ' + kvTypeInfo(vType).label;
      const idx = visible || DATA.names.map(function (_, i) { return i; });
      return {
        type: 'scatter',
        mode: 'markers+text',
        x: idx.map(function (i) { return x[i]; }),
        y: idx.map(function (i) { return DATA.ratings[i]; }),
        text: idx.map(function (i) { return DATA.names[i]; }),
        textposition: 'top center',
        textfont: { size: 9.5, color: '#334155' },
        cliponaxis: false,
        customdata: idx.map(function (i) {
          const eff = effectiveCtx(i, ctx);
          const weights = DATA.params[i] * bits / 8;
          const kv = eff * DATA.kv_kib[i] * scale * 1024 / 1e9;
          return [
            DATA.names[i], DATA.model_ids[i], DATA.ci_low[i], DATA.ci_high[i],
            DATA.n_matches[i], DATA.wins[i], DATA.losses[i], DATA.ties[i],
            DATA.match_pct[i], DATA.n_observed[i], DATA.params[i],
            weights, kv, eff, DATA.kv_kib[i] * scale, DATA.native_ctx[i]
          ];
        }),
        marker: markerStyle(idx),
        hovertemplate:
          '<b>%{customdata[0]}</b><br>' +
          '%{customdata[1]}<br>' +
          'Rating: %{y:.1f}<br>' +
          '95% CI: %{customdata[2]:.1f}–%{customdata[3]:.1f}<br>' +
          'Memory: %{x:.1f} GB<br>' +
          'Weights: %{customdata[11]:.1f} GB (%{customdata[10]:.1f}B @ ' + bits + ' bits)<br>' +
          'KV cache: %{customdata[12]:.2f} GB (' + kvLabel + ')<br>' +
          'KV/token: %{customdata[14]:.1f} KiB<br>' +
          'Context: %{customdata[13]:,} tokens<br>' +
          'Record: %{customdata[4]} matches (%{customdata[5]}W–%{customdata[6]}L–%{customdata[7]}T)<br>' +
          'Match score: %{customdata[8]:.1f}%<br>' +
          'Coverage: %{customdata[9]} / ' + DATA.n_benchmarks + ' benchmarks' +
          '<extra></extra>'
      };
    }

    function memoryLayout(x, budget, visibleCount) {
      const visible = x.filter(function (v) { return v <= budget + 1e-9; });
      const minVisible = visible.length ? Math.min.apply(null, visible) : budget;
      const lo = Math.max(0.05, minVisible * 0.8);
      const hi = Math.max(budget * 1.02, lo * 1.1, 1);
      const ticks = MEM_TICKS.filter(function (v) { return v >= lo && v <= hi; });
      const ticktext = ticks.map(function (v) {
        return (v >= 1 ? String(v) : v.toFixed(1)) + ' GB';
      });
      return {
        paper_bgcolor: '#ffffff',
        plot_bgcolor: '#ffffff',
        font: baseFont,
        margin: { l: 78, r: 96, t: 28, b: 76 },
        xaxis: {
          title: { text: 'Total memory footprint (GB: weights + KV cache)', font: { size: 14 } },
          type: 'log',
          range: [Math.log10(lo), Math.log10(hi)],
          tickvals: ticks.length ? ticks : undefined,
          ticktext: ticks.length ? ticktext : undefined,
          gridcolor: '#e2e8f0',
          zeroline: false,
          showline: true,
          linecolor: '#cbd5e1',
          ticks: 'outside',
          tickcolor: '#cbd5e1'
        },
        yaxis: {
          title: { text: 'Bradley–Terry Elo rating', font: { size: 14 } },
          range: [900, 2160],
          dtick: 100,
          gridcolor: '#e2e8f0',
          zeroline: false,
          showline: true,
          linecolor: '#cbd5e1',
          ticks: 'outside',
          tickcolor: '#cbd5e1'
        },
        shapes: [{
          type: 'line',
          xref: 'paper', x0: 0, x1: 1,
          yref: 'y', y0: 1500, y1: 1500,
          line: { color: '#94a3b8', width: 1, dash: 'dot' }
        }],
        annotations: [{
          xref: 'paper', x: 1, y: 1500,
          xanchor: 'right', yanchor: 'bottom',
          text: '1500 = league average',
          showarrow: false,
          font: { size: 10, color: '#64748b' }
        }].concat(visibleCount === 0 ? [{
          xref: 'paper', yref: 'paper', x: 0.5, y: 0.5,
          xanchor: 'center', yanchor: 'middle',
          text: 'No models fit in ' + fmtBudget(budget) + ' GB',
          showarrow: false,
          font: { size: 14, color: '#64748b' }
        }] : []),
        legend: {
          x: 0.01, y: 0.99,
          xanchor: 'left', yanchor: 'top',
          bgcolor: 'rgba(255, 255, 255, 0.75)',
          bordercolor: '#e2e8f0',
          borderwidth: 1,
          font: { size: 11 }
        },
        hoverlabel: {
          bgcolor: '#0f172a',
          bordercolor: '#0f172a',
          font: { color: '#ffffff', size: 12 }
        }
      };
    }

    let ctxMax = null;
    let ctxTokens = null;
    let vramMax = null;
    let vramBudget = null;

    function renderMemory(options) {
      const ctx = ctxTokens;
      const bits = parseInt(bitsSelect.value, 10);
      const kType = kSelect.value;
      const vType = vSelect.value;
      const kLabel = kvTypeInfo(kType).label;
      const vLabel = kvTypeInfo(vType).label;
      const x = memoryX(ctx, bits, kType, vType);
      const maxMemory = Math.max.apply(null, x);
      const newMax = Math.max(1, Math.ceil(maxMemory));
      if (vramMax === null || vramBudget === null) {
        vramBudget = newMax;
      } else if (newMax !== vramMax) {
        const wasAtMax = vramBudget >= vramMax - 1e-9;
        if (wasAtMax || vramBudget > newMax) {
          vramBudget = newMax;
        }
      } else if (vramBudget > newMax) {
        vramBudget = newMax;
      }
      vramMax = newMax;
      const budget = vramBudget;
      const allFit = budget >= maxMemory - 1e-9;
      ctxSlider.value = String(ctx);
      if (!options || options.source !== 'ctx') {
        ctxInput.value = fmtCtxK(ctx);
      }
      vramSlider.max = String(vramMax);
      vramSlider.value = String(Math.min(budget, vramMax));
      vramInput.max = fmtBudget(vramMax);
      if (!options || options.source !== 'vram') {
        vramInput.value = fmtBudget(budget);
      }
      vramValue.textContent = fmtBudget(budget) + ' GB' + (allFit ? ' (all models)' : '');
      ctxValue.textContent = fmtCtx(ctx);
      document.getElementById('mem-subtitle').textContent =
        DATA.n_models + ' models · ' + DATA.n_benchmarks + ' benchmarks · ' +
        'context ' + fmtCtx(ctx) + ' · weights ' + bits + ' bits · ' +
        'KV K ' + kLabel + ' / V ' + vLabel + ' · ' +
        '≤ ' + fmtBudget(budget) + ' GB VRAM · ' +
        'dashed line = best-so-far frontier';
      const visible = x.map(function (_, i) { return i; }).filter(function (i) {
        return x[i] <= budget + 1e-9;
      });
      const visibleX = visible.map(function (i) { return x[i]; });
      const visibleY = visible.map(function (i) { return DATA.ratings[i]; });
      Plotly.react(
        chartMemory,
        [memoryTrace(x, ctx, bits, kType, vType, visible), frontierTrace(visibleX, visibleY)],
        memoryLayout(x, budget, visible.length),
        config
      );
    }

    ctxMax = Math.max.apply(null, DATA.native_ctx);
    ctxTokens = Math.min(131072, ctxMax);
    ctxSlider.max = String(ctxMax);
    ctxSlider.value = String(ctxTokens);
    ctxInput.max = fmtCtxK(ctxMax);
    ctxInput.value = fmtCtxK(ctxTokens);
    ctxSlider.addEventListener('input', function () {
      ctxTokens = parseInt(ctxSlider.value, 10);
      ctxInput.value = fmtCtxK(ctxTokens);
      renderMemory();
    });
    ctxInput.addEventListener('input', function () {
      const raw = ctxInput.value.trim();
      if (raw === '') return;
      const value = Number(raw);
      if (!isFinite(value) || value < 0) return;
      ctxTokens = Math.min(Math.round(value * 1024), ctxMax);
      ctxSlider.value = String(ctxTokens);
      renderMemory({ source: 'ctx' });
    });
    ctxInput.addEventListener('change', function () {
      const raw = ctxInput.value.trim();
      if (raw === '') {
        ctxInput.value = fmtCtxK(ctxTokens);
        return;
      }
      const value = Number(raw);
      if (!isFinite(value) || value < 0) {
        ctxInput.value = fmtCtxK(ctxTokens);
        return;
      }
      ctxTokens = Math.min(Math.round(value * 1024), ctxMax);
      ctxInput.value = fmtCtxK(ctxTokens);
      ctxSlider.value = String(ctxTokens);
      renderMemory();
    });
    vramSlider.addEventListener('input', function () {
      vramBudget = parseFloat(vramSlider.value);
      vramInput.value = fmtBudget(vramBudget);
      renderMemory();
    });
    vramInput.addEventListener('input', function () {
      const value = parseFloat(vramInput.value);
      if (!isFinite(value) || value < 0) return;
      vramBudget = Math.min(value, vramMax);
      vramSlider.value = String(vramBudget);
      renderMemory({ source: 'vram' });
    });
    vramInput.addEventListener('change', function () {
      const value = parseFloat(vramInput.value);
      if (!isFinite(value) || value < 0) {
        vramInput.value = fmtBudget(vramBudget);
        return;
      }
      vramBudget = Math.min(value, vramMax);
      vramInput.value = fmtBudget(vramBudget);
      vramSlider.value = String(vramBudget);
      renderMemory();
    });
    bitsSelect.addEventListener('change', renderMemory);
    kSelect.addEventListener('change', renderMemory);
    vSelect.addEventListener('change', renderMemory);
    renderMemory();
    </script>
    </body>
    </html>
    """

    html = html.replace("__PAYLOAD__", payload_json)
    return html, len(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the interactive pairwise rating chart."
    )
    parser.add_argument(
        "--input",
        default=str(ROOT / "outputs_pairwise" / "pairwise_ratings.csv"),
        help="Rated models CSV from pairwise_rating.py.",
    )
    parser.add_argument(
        "--validation",
        default=str(ROOT / "outputs_pairwise" / "pairwise_validation.json"),
        help="Validation JSON from pairwise_rating.py.",
    )
    parser.add_argument(
        "--models",
        default=str(ROOT / "data" / "upstream" / "models.json"),
        help="Upstream models.json with KV cache metadata.",
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "site" / "index.html"),
        help="Destination HTML file.",
    )
    args = parser.parse_args(argv)

    html, n_models = build(
        Path(args.input), Path(args.validation), Path(args.models)
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out}: {len(html)} bytes, {n_models} models")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
