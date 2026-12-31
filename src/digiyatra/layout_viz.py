"""Self-contained 60-FPS HTML5 <canvas> passenger-dot timelapse visualizer for terminal layouts.

Driven directly by real SimPy DES per-passenger timestamps from LayoutTerminalSimulator.
Supports:
- Single large blueprint mode (any of L1-L4)
- Side-by-side synced comparison mode (2 layouts on one master clock)
- Dynamic Play/Pause, 1x/2x/5x/10x timelapse speed, timeline scrubber, Reset
- Color-coded dots (Blue=DigiYatra, Amber=Manual/Bag-Drop, Purple=Transfer, Red ring=SLA breach)
- Dynamic lane-opening slot lights + animated travelator chevrons in L2
- Accessible, zero-CDN, respects prefers-reduced-motion & pauses off-screen via content-visibility
"""
from __future__ import annotations

import json
from typing import Any, Dict, List
import numpy as np

from digiyatra.layouts import LayoutConfig, LayoutSimResult


def _r2(val: float | None) -> float:
    return -1.0 if val is None else round(float(val), 2)


def build_timelapse_payload(
    sim_result: LayoutSimResult,
    layout: LayoutConfig,
    window_start_min: float = 90.0,
    window_end_min: float = 210.0,
    max_dots: int = 650,
    start_hour: int = 4,
) -> Dict[str, Any]:
    """Pack a 2-hour peak SimPy trajectory slice into compact JSON for HTML5 canvas playback."""
    w0 = float(window_start_min)
    w1 = float(window_end_min)
    t_traces = [
        tr for tr in sim_result.traces
        if (tr.t_gate_arrive is not None and tr.t_gate_arrive >= w0 and tr.t_enter <= w1)
    ]
    total_peak_pax = len(t_traces)

    # Scale visible dot count proportionally to demand_scale so slider density shifts unmistakably
    target_cap = int(min(max_dots, max(120, round(300 * sim_result.demand_scale))))
    if len(t_traces) > target_cap:
        idx = np.linspace(0, len(t_traces) - 1, target_cap, dtype=int)
        chosen = [t_traces[i] for i in idx]
    else:
        chosen = t_traces

    # [zone, gate, typeCode, tEnter, tEntDone, tCkArr, tCkStart, tCkDone, tSecArr, tSecStart, tSecDone, tGateArr]
    # typeCode: 0 = DigiYatra Origin, 1 = Manual Origin, 2 = Inbound Transfer
    dots: List[List[float]] = []
    for tr in chosen:
        if tr.pax_type.startswith("transfer"):
            tcode = 2
        elif tr.entry_channel == "D":
            tcode = 0
        else:
            tcode = 1
        dots.append([
            int(tr.zone_id),
            int(tr.gate_idx),
            tcode,
            _r2(tr.t_enter),
            _r2(tr.t_entry_done),
            _r2(tr.t_ck_arrive),
            _r2(tr.t_ck_start),
            _r2(tr.t_ck_done),
            _r2(tr.t_sec_arrive),
            _r2(tr.t_sec_start),
            _r2(tr.t_sec_done),
            _r2(tr.t_gate_arrive),
        ])

    i0 = max(0, int(w0))
    i1 = min(len(sim_result.zone_open_ck[0]), int(w1) + 1)
    z_data = []
    for z in range(sim_result.n_zones):
        z_data.append({
            "share": round(layout.zone_shares[z], 2),
            "open_ck": [int(round(x)) for x in sim_result.zone_open_ck[z][i0:i1]],
            "open_sec": [int(round(x)) for x in sim_result.zone_open_sec[z][i0:i1]],
            "q_ck": [int(round(x)) for x in sim_result.zone_q_ck[z][i0:i1]],
            "q_sec": [int(round(x)) for x in sim_result.zone_q_sec[z][i0:i1]],
        })

    return {
        "layout_id": layout.layout_id,
        "short_label": layout.short_label,
        "name": layout.name,
        "archetype": layout.archetype_name,
        "n_zones": layout.n_zones,
        "n_gates_per_zone": layout.n_gates_per_zone,
        "has_travelator": layout.has_travelator,
        "has_dy_express": layout.pre_walk_dy_mult < 0.85,
        "dist_min_m": layout.post_sec_walk_min_m,
        "dist_max_m": layout.post_sec_walk_max_m,
        "demand_scale": round(sim_result.demand_scale, 2),
        "start_hour": int(start_hour),
        "w0": w0,
        "w1": w1,
        "total_peak_pax": total_peak_pax,
        "sample_dots": len(dots),
        "proc_p95": round(sim_result.processing_tat_p95_min, 2),
        "e2g_p95": round(sim_result.entry_to_gate_p95_min, 2),
        "walk_mean": round(sim_result.post_sec_walk_mean_min, 2),
        "inr_cost_day": round(sim_result.inr_cost_day, 0),
        "zones": z_data,
        "dots": dots,
    }


def render_layout_timelapse_html(
    payloads: List[Dict[str, Any]],
    height: int = 560,
    tat_sla_min: float = 15.0,
    e2g_sla_min: float = 20.0,
) -> str:
    """Return a self-contained HTML/CSS/JS string rendering 1 or 2 synced timelapse canvases."""
    if not payloads or len(payloads) > 2:
        raise ValueError("render_layout_timelapse_html expects 1 or 2 layout payloads")

    data_json = json.dumps(payloads, separators=(",", ":"))
    is_dual = len(payloads) == 2
    canvas_h = 370 if not is_dual else 340
    grid_cols = "1fr 1fr" if is_dual else "1fr"
    w0 = payloads[0]["w0"]
    w1 = payloads[0]["w1"]
    mid_t = round((w0 + w1) * 0.375, 1)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #FFFFFF;
    color: #1F2937;
    padding: 4px 2px;
  }}
  .player-shell {{
    content-visibility: auto;
    contain-intrinsic-size: auto none auto {height}px;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    background: #F8FAFC;
    padding: 12px 14px;
  }}
  .controls-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 10px;
  }}
  .btn {{
    appearance: none;
    border: 1px solid #1B365D;
    background: #1B365D;
    color: #FFFFFF;
    font-size: 12.5px;
    font-weight: 600;
    padding: 6px 14px;
    border-radius: 6px;
    cursor: pointer;
    transition: background-color 0.15s ease;
  }}
  .btn:hover {{ background: #264B80; }}
  .btn:focus-visible {{ outline: 2px solid #2563EB; outline-offset: 2px; }}
  .btn-ghost {{
    background: #FFFFFF;
    color: #1B365D;
    border: 1px solid #CBD5E1;
  }}
  .btn-ghost:hover {{ background: #EFF6FF; }}
  .speed-group {{
    display: inline-flex;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    overflow: hidden;
  }}
  .speed-btn {{
    appearance: none;
    background: #FFFFFF;
    border: 0;
    border-right: 1px solid #CBD5E1;
    color: #334155;
    font-size: 11.5px;
    font-weight: 600;
    padding: 5px 9px;
    cursor: pointer;
  }}
  .speed-btn:last-child {{ border-right: 0; }}
  .speed-btn.active {{ background: #1B365D; color: #FFFFFF; }}
  .speed-btn:focus-visible {{ outline: 2px solid #2563EB; outline-offset: -2px; }}
  .clock-badge {{
    font-variant-numeric: tabular-nums;
    font-size: 13px;
    font-weight: 700;
    color: #1B365D;
    background: #E2E8F0;
    padding: 4px 10px;
    border-radius: 6px;
    min-width: 84px;
    text-align: center;
  }}
  .scrubber-wrap {{
    flex: 1 1 200px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .scrubber-wrap label {{
    font-size: 11.5px;
    color: #475569;
    font-weight: 600;
    white-space: nowrap;
  }}
  input[type="range"]#tl-scrubber {{
    width: 100%;
    accent-color: #1B365D;
    cursor: pointer;
    height: 22px;
  }}
  input[type="range"]#tl-scrubber:focus-visible {{
    outline: 2px solid #1B365D;
    outline-offset: 2px;
  }}
  .canvas-grid {{
    display: grid;
    grid-template-columns: {grid_cols};
    gap: 12px;
  }}
  .panel {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    overflow: hidden;
  }}
  .panel-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 7px 11px;
    background: #F1F5F9;
    border-bottom: 1px solid #E2E8F0;
    font-size: 12px;
    gap: 8px;
  }}
  .panel-title {{
    font-weight: 700;
    color: #0F172A;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .panel-meta {{
    font-size: 11px;
    color: #475569;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  canvas {{
    display: block;
    width: 100%;
    height: {canvas_h}px;
    background: #FAFBFD;
  }}
  .hud {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 8px;
    padding: 7px 11px;
    background: #F8FAFC;
    border-top: 1px solid #E2E8F0;
    font-size: 11.2px;
    color: #334155;
    font-variant-numeric: tabular-nums;
  }}
  .hud strong {{ color: #0F172A; }}
  .hud .warn {{ color: #B91C1C; font-weight: 700; }}
  .hud .ok {{ color: #047857; font-weight: 700; }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    margin-top: 9px;
    font-size: 11.2px;
    color: #475569;
    align-items: center;
  }}
  .lg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .dot-sw {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .ring-sw {{ width: 10px; height: 10px; border-radius: 50%; border: 2px solid #DC2626; display: inline-block; }}
  .lane-sw {{ width: 10px; height: 6px; border-radius: 2px; background: #10B981; display: inline-block; }}
  .trav-sw {{ width: 14px; height: 6px; border-radius: 2px; background: #DBEAFE; border: 1px solid #3B82F6; display: inline-block; }}
</style>
</head>
<body>
<div class="player-shell" id="player-shell">
  <div class="controls-bar">
    <button type="button" class="btn" id="btn-play">Pause</button>
    <button type="button" class="btn btn-ghost" id="btn-reset">Reset</button>
    <div class="speed-group" role="group" aria-label="Timelapse speed">
      <button type="button" class="speed-btn" data-speed="1">1&times;</button>
      <button type="button" class="speed-btn" data-speed="2">2&times;</button>
      <button type="button" class="speed-btn active" data-speed="5">5&times;</button>
      <button type="button" class="speed-btn" data-speed="10">10&times;</button>
    </div>
    <span class="clock-badge" id="clock-readout" aria-live="polite">05:30 IST</span>
    <div class="scrubber-wrap">
      <label for="tl-scrubber">Timeline</label>
      <input type="range" id="tl-scrubber" min="{w0}" max="{w1}" step="0.25" value="{w0}" aria-label="Timelapse clock scrubber" />
    </div>
  </div>
  <div class="canvas-grid" id="canvas-grid"></div>
  <div class="legend">
    <span class="lg-item"><span class="dot-sw" style="background:#2563EB"></span>DigiYatra Pax</span>
    <span class="lg-item"><span class="dot-sw" style="background:#D97706"></span>Manual / Bag-Drop Pax</span>
    <span class="lg-item"><span class="dot-sw" style="background:#7C3AED"></span>Inbound Transfer Pax</span>
    <span class="lg-item"><span class="ring-sw"></span>Red Ring: Elapsed &gt; SLA</span>
    <span class="lg-item"><span class="lane-sw"></span>Active Open Lane</span>
    <span class="lg-item"><span class="trav-sw"></span>Moving Walkway (L2)</span>
    <span class="lg-item" id="dot-scale-note" style="margin-left:auto;font-weight:600;color:#1E293B;"></span>
  </div>
</div>

<script>
(() => {{
  const PAYLOADS = {data_json};
  const TAT_SLA = {tat_sla_min};
  const E2G_SLA = {e2g_sla_min};
  const W0 = {w0};
  const W1 = {w1};
  const prefersReduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const grid = document.getElementById('canvas-grid');
  const btnPlay = document.getElementById('btn-play');
  const btnReset = document.getElementById('btn-reset');
  const scrubber = document.getElementById('tl-scrubber');
  const clockEl = document.getElementById('clock-readout');
  const speedBtns = Array.from(document.querySelectorAll('.speed-btn'));
  const shell = document.getElementById('player-shell');
  const dotScaleEl = document.getElementById('dot-scale-note');
  if (dotScaleEl && PAYLOADS.length > 0) {{
    const approxPax = Math.max(1, Math.round(PAYLOADS[0].total_peak_pax / Math.max(1, PAYLOADS[0].sample_dots)));
    dotScaleEl.textContent = approxPax > 1 ? `1 dot ≈ ${{approxPax}} pax (HUD shows full queues)` : '1 dot = 1 pax';
  }}

  let simT = prefersReduced ? {mid_t} : W0;
  let playing = !prefersReduced;
  let speed = 5;
  let isVisible = true;
  let rafId = null;
  let lastTs = null;
  const BASE_MIN_PER_SEC = 0.65; // 5x => ~3.25 sim min per real second (~37s full 2-hr timelapse)

  function fmtClock(startHr, tMin) {{
    const total = Math.round(startHr * 60 + tMin);
    const hh = String(Math.floor(total / 60) % 24).padStart(2, '0');
    const mm = String(total % 60).padStart(2, '0');
    return `${{hh}}:${{mm}} IST`;
  }}

  function setPlayUI() {{
    btnPlay.textContent = playing ? 'Pause' : 'Play';
  }}

  const panels = PAYLOADS.map((p, idx) => {{
    const card = document.createElement('div');
    card.className = 'panel';
    const e2gClass = p.e2g_p95 <= E2G_SLA ? 'ok' : 'warn';
    const procClass = p.proc_p95 <= TAT_SLA ? 'ok' : 'warn';
    card.innerHTML = `
      <div class="panel-head">
        <span class="panel-title">${{p.name}}</span>
        <span class="panel-meta">${{p.demand_scale.toFixed(1)}}&times; vol &middot; ${{p.total_peak_pax.toLocaleString()}} peak pax</span>
      </div>
      <canvas id="cv-${{idx}}" role="img" aria-label="Passenger timelapse blueprint for ${{p.name}}"></canvas>
      <div class="hud" id="hud-${{idx}}">
        <span>Active: <strong data-k="act">0</strong></span>
        <span>CK Q: <strong data-k="qck">0</strong></span>
        <span>SEC Q: <strong data-k="qsec">0</strong></span>
        <span>Open Lanes: <strong data-k="lanes">0/0</strong></span>
        <span>Proc P95: <span class="${{procClass}}">${{p.proc_p95.toFixed(1)}}m</span></span>
        <span>Entry&rarr;Gate P95: <span class="${{e2gClass}}">${{p.e2g_p95.toFixed(1)}}m</span></span>
      </div>
    `;
    grid.appendChild(card);
    const cv = card.querySelector('canvas');
    const ctx = cv.getContext('2d');
    const hud = card.querySelector('.hud');
    return {{ p, cv, ctx, hud, width: 600, height: {canvas_h}, dpr: 1 }};
  }});

  function resizeAll() {{
    for (const st of panels) {{
      const rect = st.cv.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      st.width = Math.max(300, rect.width);
      st.height = Math.max(220, rect.height);
      st.dpr = dpr;
      st.cv.width = Math.round(st.width * dpr);
      st.cv.height = Math.round(st.height * dpr);
    }}
  }}

  function lerp(a, b, f) {{ return a + (b - a) * f; }}

  function drawRoundedRect(ctx, x, y, w, h, r) {{
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }}

  function zoneGeometry(W, H, p, zIdx) {{
    const padX = 16;
    const padY = 14;
    const nZ = p.n_zones;
    if (nZ === 1) {{
      const top = padY + 6;
      const bot = H - padY - 4;
      return buildRowGeom(padX, top, W - 2 * padX, bot - top, p, 0, 'Main Terminal');
    }}
    if (nZ === 2) {{
      const gap = 14;
      const totalH = H - 2 * padY - gap;
      const hA = totalH * 0.56;
      const hB = totalH - hA;
      if (zIdx === 0) return buildRowGeom(padX, padY, W - 2 * padX, hA, p, 0, 'Pier A (60% Load)');
      return buildRowGeom(padX, padY + hA + gap, W - 2 * padX, hB, p, 1, 'Pier B (40% Load)');
    }}
    // 4 micro-pods arranged in a clean 2x2 grid
    const gapX = 12, gapY = 12;
    const colW = (W - 2 * padX - gapX) / 2;
    const rowH = (H - 2 * padY - gapY) / 2;
    const col = zIdx % 2;
    const row = Math.floor(zIdx / 2);
    const pct = Math.round(p.zones[zIdx].share * 100);
    return buildRowGeom(padX + col * (colW + gapX), padY + row * (rowH + gapY), colW, rowH, p, zIdx, `Pod ${{zIdx + 1}} (${{pct}}%)`);
  }}

  function buildRowGeom(x, y, w, h, p, zIdx, label) {{
    // Relative horizontal zones: Entry | CK | SEC | Concourse Walk + Gates
    const isPod = p.n_zones === 4;
    const xEnt = x + w * (isPod ? 0.11 : 0.08);
    const xCk = x + w * (isPod ? 0.34 : 0.25);
    const xSec = x + w * (isPod ? 0.58 : 0.45);
    const xWalkStart = x + w * (isPod ? 0.67 : 0.52);
    const xGateEnd = x + w * (isPod ? 0.94 : 0.96);
    const cy = y + h * (p.has_dy_express && !isPod ? 0.58 : 0.54);
    const maxWalkFrac = p.n_zones === 1 ? 1.0 : (p.n_zones === 2 ? 0.58 : 0.28);
    const actualGateEnd = xWalkStart + (xGateEnd - xWalkStart) * maxWalkFrac;
    return {{ x, y, w, h, label, xEnt, xCk, xSec, xWalkStart, xGateEnd: actualGateEnd, xFullRight: x + w, cy, isPod, zIdx }};
  }}

  function drawPanel(st, tNow) {{
    const {{ p, ctx, width: W, height: H, dpr }} = st;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    // Subtle blueprint grid
    ctx.strokeStyle = '#EEF2F6';
    ctx.lineWidth = 1;
    for (let gx = 0; gx < W; gx += 28) {{
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke();
    }}
    for (let gy = 0; gy < H; gy += 28) {{
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke();
    }}

    const mIdx = Math.max(0, Math.min(p.zones[0].open_ck.length - 1, Math.floor(tNow - W0)));
    const geoms = [];
    let totOpenCk = 0, totOpenSec = 0, totQCk = 0, totQSec = 0;

    for (let z = 0; z < p.n_zones; z++) {{
      const g = zoneGeometry(W, H, p, z);
      geoms.push(g);
      const zd = p.zones[z];
      const oCk = zd.open_ck[mIdx] || 0;
      const oSec = zd.open_sec[mIdx] || 0;
      totOpenCk += oCk;
      totOpenSec += oSec;
      totQCk += zd.q_ck[mIdx] || 0;
      totQSec += zd.q_sec[mIdx] || 0;

      // Zone footprint box
      drawRoundedRect(ctx, g.x, g.y, g.w, g.h, 8);
      ctx.fillStyle = '#FFFFFF';
      ctx.fill();
      ctx.strokeStyle = '#CBD5E1';
      ctx.lineWidth = 1.1;
      ctx.stroke();

      // Zone header label
      ctx.fillStyle = '#1E293B';
      ctx.font = `700 ${{g.isPod ? 10 : 11}}px -apple-system, sans-serif`;
      ctx.textAlign = 'left';
      ctx.fillText(g.label, g.x + 8, g.y + 14);

      // Stage headers (Entry / Check-In / Security / Gates)
      const hdrY = g.y + (g.isPod ? 24 : 25);
      ctx.fillStyle = '#64748B';
      ctx.font = `600 ${{g.isPod ? 8.5 : 9.5}}px -apple-system, sans-serif`;
      ctx.textAlign = 'center';
      ctx.fillText('ENTRY', g.xEnt, hdrY);
      ctx.fillText('CHECK-IN', g.xCk, hdrY);
      ctx.fillText('SECURITY', g.xSec, hdrY);
      ctx.fillText(`GATES (${{Math.round(p.dist_min_m)}}–${{Math.round(p.dist_max_m)}}m)`, (g.xWalkStart + g.xGateEnd) / 2, hdrY);

      // L2 DigiYatra Express Corridor band (placed cleanly below stage headers)
      if (p.has_dy_express && !g.isPod) {{
        const dyY = hdrY + 7;
        ctx.fillStyle = 'rgba(37, 99, 235, 0.09)';
        drawRoundedRect(ctx, g.xEnt - 10, dyY, g.xSec - g.xEnt + 18, 16, 4);
        ctx.fill();
        ctx.fillStyle = '#1D4ED8';
        ctx.font = '600 9px -apple-system, sans-serif';
        ctx.textAlign = 'left';
        ctx.fillText('DIGIYATRA EXPRESS (-35% WALK)', g.xEnt, dyY + 11);
      }}

      // Draw Entry bank
      ctx.fillStyle = '#E0E7FF';
      drawRoundedRect(ctx, g.xEnt - 10, g.cy - g.h * 0.25, 20, g.h * 0.50, 4);
      ctx.fill();
      ctx.strokeStyle = '#6366F1';
      ctx.lineWidth = 0.8;
      ctx.stroke();

      // Draw dynamic Check-In counter slots
      const maxSlotsCk = Math.min(g.isPod ? 10 : 18, Math.max(4, Math.max(...zd.open_ck)));
      const slotH_ck = Math.min(9, (g.h * 0.58) / maxSlotsCk);
      const yTopCk = g.cy - (maxSlotsCk * slotH_ck) / 2;
      for (let i = 0; i < maxSlotsCk; i++) {{
        const active = i < Math.round((oCk / Math.max(1, Math.max(...zd.open_ck))) * maxSlotsCk);
        ctx.fillStyle = active ? '#10B981' : '#E2E8F0';
        ctx.fillRect(g.xCk - 7, yTopCk + i * slotH_ck + 1, 14, Math.max(2, slotH_ck - 2));
      }}

      // Draw dynamic Security X-ray lane slots
      const maxSlotsSec = Math.min(g.isPod ? 8 : 16, Math.max(4, Math.max(...zd.open_sec)));
      const slotH_sec = Math.min(10, (g.h * 0.56) / maxSlotsSec);
      const yTopSec = g.cy - (maxSlotsSec * slotH_sec) / 2;
      for (let i = 0; i < maxSlotsSec; i++) {{
        const active = i < Math.round((oSec / Math.max(1, Math.max(...zd.open_sec))) * maxSlotsSec);
        ctx.fillStyle = active ? '#1B365D' : '#E2E8F0';
        ctx.fillRect(g.xSec - 8, yTopSec + i * slotH_sec + 1, 16, Math.max(2, slotH_sec - 2));
      }}

      // Draw boarding pier corridor
      const pierH = Math.max(24, g.h * (g.isPod ? 0.38 : 0.34));
      drawRoundedRect(ctx, g.xWalkStart, g.cy - pierH / 2, Math.max(30, g.xGateEnd - g.xWalkStart), pierH, 6);
      ctx.fillStyle = '#F1F5F9';
      ctx.fill();
      ctx.strokeStyle = '#94A3B8';
      ctx.lineWidth = 0.9;
      ctx.stroke();

      // Animated Travelator chevrons in L2
      if (p.has_travelator) {{
        const tStart = g.xWalkStart + 18;
        const tLen = Math.max(20, g.xGateEnd - tStart - 16);
        ctx.fillStyle = '#DBEAFE';
        ctx.fillRect(tStart, g.cy - 9, tLen, 18);
        ctx.strokeStyle = '#3B82F6';
        ctx.lineWidth = 0.9;
        ctx.strokeRect(tStart, g.cy - 9, tLen, 18);
        const offset = ((tNow * 24) % 18);
        ctx.strokeStyle = '#1D4ED8';
        ctx.lineWidth = 1.6;
        for (let cx = tStart + offset; cx < tStart + tLen - 6; cx += 18) {{
          ctx.beginPath();
          ctx.moveTo(cx, g.cy - 5);
          ctx.lineTo(cx + 5, g.cy);
          ctx.lineTo(cx, g.cy + 5);
          ctx.stroke();
        }}
      }}

      // Draw Gate boxes along pier
      const nG = p.n_gates_per_zone;
      for (let gi = 0; gi < nG; gi++) {{
        const frac = nG <= 1 ? 0.5 : gi / (nG - 1);
        const gx = lerp(g.xWalkStart + 12, g.xGateEnd - 10, frac);
        const topSide = gi % 2 === 0;
        const gy = topSide ? g.cy - pierH / 2 - 11 : g.cy + pierH / 2 + 2;
        ctx.fillStyle = '#E2E8F0';
        ctx.fillRect(gx - 6, gy, 12, 9);
        ctx.fillStyle = '#334155';
        ctx.font = '600 7.5px -apple-system, sans-serif';
        ctx.textAlign = 'center';
        const prefix = p.n_zones === 1 ? 'G' : (p.n_zones === 2 ? (z === 0 ? 'A' : 'B') : `P${{z + 1}}-`);
        ctx.fillText(`${{prefix}}${{gi + 1}}`, gx, topSide ? gy - 2 : gy + 16);
      }}
    }}

    // Draw passenger dots from REAL SimPy timestamps
    let activeCount = 0;
    const ckQIdx = new Array(p.n_zones).fill(0);
    const secQIdx = new Array(p.n_zones).fill(0);
    const pulsePhase = 0.5 + 0.5 * Math.sin(performance.now() * 0.006); // ~0.95 Hz (well below WCAG 3 Hz)

    for (let i = 0; i < p.dots.length; i++) {{
      const d = p.dots[i];
      // [zone, gate, typeCode, tEnter, tEntDone, tCkArr, tCkStart, tCkDone, tSecArr, tSecStart, tSecDone, tGateArr]
      const z = d[0], gate = d[1], tcode = d[2];
      const tEnter = d[3], tEntDone = d[4], tCkArr = d[5], tCkStart = d[6], tCkDone = d[7];
      const tSecArr = d[8], tSecStart = d[9], tSecDone = d[10], tGateArr = d[11];
      if (tNow < tEnter || tNow > tGateArr + 1.2) continue;
      activeCount++;

      const g = geoms[z];
      const jitter = ((i * 37) % 19 - 9) * (g.isPod ? 1.1 : 2.1);
      const isDY = tcode === 0;
      const laneOffsetY = (p.has_dy_express && isDY && !g.isPod) ? (g.y + 30 - g.cy) : jitter;
      const nG = p.n_gates_per_zone;
      const gFrac = nG <= 1 ? 0.5 : gate / (nG - 1);
      const gx = lerp(g.xWalkStart + 12, g.xGateEnd - 10, gFrac);
      const pierH = Math.max(24, g.h * (g.isPod ? 0.38 : 0.34));
      const gy = (gate % 2 === 0) ? (g.cy - pierH / 2 - 4) : (g.cy + pierH / 2 + 4);

      let px = g.xEnt, py = g.cy + laneOffsetY;
      let breach = false;
      const elapsed = tNow - tEnter;

      if (tNow < tSecDone && elapsed > TAT_SLA) breach = true;
      else if (tNow >= tSecDone && elapsed > E2G_SLA) breach = true;

      if (tcode === 2 && tCkArr < 0) {{
        // Airside transfer arrives directly into security walk
        if (tNow < tSecArr) {{
          const f = Math.max(0, Math.min(1, (tNow - tEnter) / Math.max(0.05, tSecArr - tEnter)));
          px = lerp(g.xSec - 30, g.xSec - 14, f);
          py = g.y + g.h - 14 - f * (g.h * 0.32);
        }} else if (tNow < tSecStart) {{
          const qi = secQIdx[z]++;
          const col = Math.floor(qi / 7), row = qi % 7;
          px = g.xSec - 16 - col * 5.2;
          py = g.cy + (row - 3) * 6.0;
        }} else if (tNow < tSecDone) {{
          px = g.xSec;
          py = g.cy + jitter * 0.7;
        }} else {{
          const f = Math.max(0, Math.min(1, (tNow - tSecDone) / Math.max(0.05, tGateArr - tSecDone)));
          px = lerp(g.xWalkStart, gx, f);
          py = f > 0.85 ? lerp(g.cy, gy, (f - 0.85) / 0.15) : g.cy + jitter * 0.35;
        }}
      }} else if (tNow < tEntDone && tEntDone >= 0) {{
        px = g.xEnt;
        py = g.cy + laneOffsetY;
      }} else if (tCkArr >= 0 && tNow < tCkArr) {{
        const startT = tEntDone >= 0 ? tEntDone : tEnter;
        const f = Math.max(0, Math.min(1, (tNow - startT) / Math.max(0.05, tCkArr - startT)));
        px = lerp(g.xEnt + 10, g.xCk - 14, f);
        py = g.cy + laneOffsetY;
      }} else if (tCkArr >= 0 && tNow < tCkStart) {{
        const qi = ckQIdx[z]++;
        const col = Math.floor(qi / 7), row = qi % 7;
        px = g.xCk - 15 - col * 5.2;
        py = g.cy + (row - 3) * 6.0;
      }} else if (tCkArr >= 0 && tNow < tCkDone) {{
        px = g.xCk;
        py = g.cy + jitter * 0.8;
      }} else if (tNow < tSecArr) {{
        const startT = tCkDone >= 0 ? tCkDone : (tEntDone >= 0 ? tEntDone : tEnter);
        const startX = tCkDone >= 0 ? g.xCk + 8 : g.xEnt + 10;
        const f = Math.max(0, Math.min(1, (tNow - startT) / Math.max(0.05, tSecArr - startT)));
        px = lerp(startX, g.xSec - 14, f);
        py = g.cy + laneOffsetY;
      }} else if (tNow < tSecStart) {{
        const qi = secQIdx[z]++;
        const col = Math.floor(qi / 7), row = qi % 7;
        px = g.xSec - 16 - col * 5.2;
        py = g.cy + (row - 3) * 6.0;
      }} else if (tNow < tSecDone) {{
        px = g.xSec;
        py = g.cy + jitter * 0.7;
      }} else if (tNow <= tGateArr) {{
        const f = Math.max(0, Math.min(1, (tNow - tSecDone) / Math.max(0.05, tGateArr - tSecDone)));
        px = lerp(g.xWalkStart, gx, f);
        py = f > 0.85 ? lerp(g.cy, gy, (f - 0.85) / 0.15) : g.cy + jitter * 0.35;
      }} else {{
        px = gx;
        py = gy;
      }}

      const rDot = g.isPod ? 2.8 : 3.4;
      if (breach) {{
        ctx.beginPath();
        ctx.arc(px, py, rDot + 2.2 + pulsePhase * 1.2, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(220, 38, 38, 0.85)';
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }}
      ctx.beginPath();
      ctx.arc(px, py, rDot, 0, Math.PI * 2);
      ctx.fillStyle = tcode === 0 ? '#2563EB' : (tcode === 1 ? '#D97706' : '#7C3AED');
      ctx.fill();
    }}

    // Update live HUD
    st.hud.querySelector('[data-k="act"]').textContent = String(activeCount);
    st.hud.querySelector('[data-k="qck"]').textContent = String(totQCk);
    st.hud.querySelector('[data-k="qsec"]').textContent = String(totQSec);
    st.hud.querySelector('[data-k="lanes"]').textContent = `${{totOpenCk}} CK / ${{totOpenSec}} SEC`;
  }}

  function renderFrame() {{
    const clk = fmtClock(PAYLOADS[0].start_hour, simT);
    clockEl.textContent = clk;
    scrubber.value = String(simT);
    scrubber.setAttribute('aria-valuetext', clk);
    for (const st of panels) drawPanel(st, simT);
  }}

  function tick(ts) {{
    if (!playing || !isVisible) {{
      lastTs = null;
      rafId = null;
      return;
    }}
    if (lastTs === null) lastTs = ts;
    const dtSec = Math.min(0.1, (ts - lastTs) / 1000);
    lastTs = ts;
    simT += dtSec * BASE_MIN_PER_SEC * speed;
    if (simT > W1) simT = W0;
    renderFrame();
    rafId = requestAnimationFrame(tick);
  }}

  function ensureLoop() {{
    if (playing && isVisible && rafId === null) {{
      rafId = requestAnimationFrame(tick);
    }}
  }}

  btnPlay.addEventListener('click', () => {{
    playing = !playing;
    setPlayUI();
    if (playing) ensureLoop();
  }});

  btnReset.addEventListener('click', () => {{
    simT = W0;
    renderFrame();
  }});

  for (const b of speedBtns) {{
    b.addEventListener('click', () => {{
      speed = Number(b.dataset.speed);
      speedBtns.forEach(x => x.classList.toggle('active', x === b));
    }});
  }}

  scrubber.addEventListener('input', () => {{
    simT = Number(scrubber.value);
    renderFrame();
  }});

  // Pause rendering when scrolled out of view (modern contentvisibilityautostatechange + fallback)
  if ('contentVisibility' in document.documentElement.style) {{
    shell.addEventListener('contentvisibilityautostatechange', (e) => {{
      isVisible = !e.skipped;
      if (isVisible) {{ renderFrame(); ensureLoop(); }}
    }});
  }} else if ('IntersectionObserver' in window) {{
    const obs = new IntersectionObserver((entries) => {{
      isVisible = entries.some(en => en.isIntersecting);
      if (isVisible) {{ renderFrame(); ensureLoop(); }}
    }}, {{ rootMargin: '150px' }});
    obs.observe(shell);
  }}

  window.addEventListener('resize', () => {{
    resizeAll();
    renderFrame();
  }});

  setPlayUI();
  resizeAll();
  renderFrame();
  ensureLoop();
}})();
</script>
</body>
</html>"""
