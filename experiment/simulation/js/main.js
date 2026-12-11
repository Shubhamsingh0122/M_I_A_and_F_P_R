(() => {
  'use strict';

// =========================================================================
// 1. LAB STATE & PHYSICS ENGINE
// =========================================================================
const state = {
  tiltX: 0.0,        // mrad [-3.0, 3.0]
  tiltY: 0.0,        // mrad [-3.0, 3.0]
  dispUm: 14.0,      // micrometers [-25.0, 25.0]
  lambdaNm: 632.8,   // nanometers [400, 700]
  autoScan: false,
  showRays: false,
  reconMode: 'unwrapped', // 'unwrapped' | 'wrapped' | 'reconstructed'
  psiRunning: false,
  psiStep: 0,
  psiLastResult: null,
  logs: []
};

// Physical Constants for consistent rendering across Shader, 2D Canvas, and Reconstruction
const THETA_MAX = 0.42;              // rad half-angle of diverging beam at screen edge (r=1)
const TAN_THETA_MAX = Math.tan(THETA_MAX);
const W_BEAM = 0.72;                 // Gaussian beam 1/e^2 waist in normalized screen coords
const TILT_W_UM = 1200.0;            // Effective illuminated half-width (um) for tilt Fizeau wedge
const SPOT_SHIFT_PER_MRAD = 0.24;    // Normalized screen shift per mrad of mirror tilt

function wavelengthToRGB(nm) {
  let r = 0, g = 0, b = 0;
  if (nm >= 380 && nm < 440) {
    r = -(nm - 440) / (440 - 380); g = 0; b = 1;
  } else if (nm >= 440 && nm < 490) {
    r = 0; g = (nm - 440) / (490 - 440); b = 1;
  } else if (nm >= 490 && nm < 510) {
    r = 0; g = 1; b = -(nm - 510) / (510 - 490);
  } else if (nm >= 510 && nm < 580) {
    r = (nm - 510) / (580 - 510); g = 1; b = 0;
  } else if (nm >= 580 && nm < 645) {
    r = 1; g = -(nm - 645) / (645 - 580); b = 0;
  } else if (nm >= 645 && nm <= 750) {
    r = 1; g = 0; b = 0;
  }
  // Keep deep violet and far red comfortably visible
  let factor = 1.0;
  if (nm >= 380 && nm < 420) factor = 0.55 + 0.45 * (nm - 380) / (420 - 380);
  else if (nm > 660 && nm <= 750) factor = 0.65 + 0.35 * (750 - nm) / (750 - 660);

  const gamma = 0.8;
  return [
    Math.pow(r * factor, gamma),
    Math.pow(g * factor, gamma),
    Math.pow(b * factor, gamma)
  ];
}

function computeOpticsAt(u, v, dispUm = state.dispUm, phaseOffsetRad = 0) {
  const lambdaUm = state.lambdaNm * 0.001;
  const r2 = u * u + v * v;
  const cosTheta = 1.0 / Math.sqrt(1.0 + r2 * TAN_THETA_MAX * TAN_THETA_MAX);

  // Haidinger circular OPD + Fizeau tilt wedge OPD
  const opdCircUm = 2.0 * dispUm * cosTheta;
  const opdTiltUm = 2.0 * (state.tiltX * 1e-3 * u * TILT_W_UM + state.tiltY * 1e-3 * v * TILT_W_UM);
  const totalOpdUm = opdCircUm + opdTiltUm;

  const phi = (2.0 * Math.PI / lambdaUm) * totalOpdUm + phaseOffsetRad;

  // Spot separation due to tilt
  const sx = state.tiltX * SPOT_SHIFT_PER_MRAD;
  const sy = state.tiltY * SPOT_SHIFT_PER_MRAD;

  const e1 = Math.exp(-r2 / (W_BEAM * W_BEAM));
  const e2 = Math.exp(-((u - sx) * (u - sx) + (v - sy) * (v - sy)) / (W_BEAM * W_BEAM));
  const intensity = 0.25 * (e1 * e1 + e2 * e2 + 2.0 * e1 * e2 * Math.cos(phi));

  return { intensity, phi, totalOpdUm, e1, e2 };
}

function getLabMetrics() {
  const lambdaUm = state.lambdaNm * 0.001;
  const tiltMag = Math.hypot(state.tiltX, state.tiltY);
  const spotSep = tiltMag * SPOT_SHIFT_PER_MRAD;
  // Analytical global fringe visibility from Gaussian overlap
  const visibility = Math.exp(-(spotSep * spotSep) / (2.0 * W_BEAM * W_BEAM));
  const cosEdge = 1.0 / Math.sqrt(1.0 + TAN_THETA_MAX * TAN_THETA_MAX);
  const ringCount = Math.abs(2.0 * state.dispUm * (1.0 - cosEdge)) / lambdaUm;
  const center = computeOpticsAt(0, 0);
  const centerOrder = (2.0 * state.dispUm) / lambdaUm;

  let status = 'ALIGNED';
  if (tiltMag > 0.65) status = 'MISALIGNED';
  else if (tiltMag > 0.20) status = 'NEAR ALIGN';

  return {
    tiltMag,
    visibility,
    ringCount,
    centerIntensity: center.intensity,
    centerOrder,
    status
  };
}

// =========================================================================
// 2. FOUR-STEP PHASE SHIFTING & 2D UNWRAPPING RECONSTRUCTION
// =========================================================================
const GRID_N = 65; // Odd size so center pixel is exact (32, 32)
// Fixed deterministic sensor noise per PSI bucket so live 4-Step PSI RMSE is realistic and never static
const PSI_NOISE_TABLE = new Float32Array(GRID_N * GRID_N * 4);
function reseedPSINoise(seedVal = 1337) {
  let s = (seedVal >>> 0) || 1;
  for (let k = 0; k < PSI_NOISE_TABLE.length; k++) {
    s = (1664525 * s + 1013904223) >>> 0;
    const u1 = s / 4294967296;
    s = (1664525 * s + 1013904223) >>> 0;
    const u2 = s / 4294967296;
    // Triangular zero-mean sensor readout noise ~ [-0.030, +0.030]
    PSI_NOISE_TABLE[k] = (u1 - u2) * 0.030;
  }
}
reseedPSINoise(1337);

const reconBuffers = {
  wrapped: new Float32Array(GRID_N * GRID_N),
  unwrapped: new Float32Array(GRID_N * GRID_N),
  reconIntensity: new Float32Array(GRID_N * GRID_N),
  obsIntensity: new Float32Array(GRID_N * GRID_N),
  maxOpdWaves: 0,
  minOpdWaves: 0,
  rmse: 0,
  phaseSpanRad: 0
};

function runReconstruction(useFourStepPSI = true, refreshNoise = false) {
  const N = GRID_N;
  const total = N * N;
  const { wrapped, unwrapped, reconIntensity, obsIntensity } = reconBuffers;
  const half = (N - 1) / 2;

  if (!state.showRays) {
    wrapped.fill(0);
    unwrapped.fill(0);
    reconIntensity.fill(0);
    obsIntensity.fill(0);
    reconBuffers.minOpdWaves = 0;
    reconBuffers.maxOpdWaves = 0;
    reconBuffers.phaseSpanRad = 0;
    reconBuffers.rmse = 0;
    return;
  }

  if (refreshNoise) {
    reseedPSINoise(Date.now() & 0xffffff);
  }

  const lambdaUm = state.lambdaNm * 0.001;
  const twoPiOverLambda = (2.0 * Math.PI) / lambdaUm;
  const invW2 = 1.0 / (W_BEAM * W_BEAM);
  const tan2 = TAN_THETA_MAX * TAN_THETA_MAX;
  const twoDisp = 2.0 * state.dispUm;
  const tiltXUm = state.tiltX * 1e-3 * TILT_W_UM;
  const tiltYUm = state.tiltY * 1e-3 * TILT_W_UM;
  const sx = state.tiltX * SPOT_SHIFT_PER_MRAD;
  const sy = state.tiltY * SPOT_SHIFT_PER_MRAD;
  const invNm1 = 1.0 / (N - 1);
  const usePsiMode = useFourStepPSI !== false;

  // Capture 4 phase-shifted frames (0, pi/2, pi, 3pi/2) with zero per-pixel object allocations
  for (let j = 0; j < N; j++) {
    const v = -((j * invNm1) * 2.0 - 1.0) * 0.88;
    const v2 = v * v;
    const vy2 = (v - sy) * (v - sy);
    const opdTiltY = 2.0 * v * tiltYUm;
    const rowOff = j * N;

    for (let i = 0; i < N; i++) {
      const u = ((i * invNm1) * 2.0 - 1.0) * 0.88;
      const r2 = u * u + v2;
      const cosTheta = 1.0 / Math.sqrt(1.0 + r2 * tan2);
      const totalOpdUm = twoDisp * cosTheta + (2.0 * u * tiltXUm + opdTiltY);
      const phi = twoPiOverLambda * totalOpdUm;

      const e1 = Math.exp(-r2 * invW2);
      const du = u - sx;
      const e2 = Math.exp(-(du * du + vy2) * invW2);
      const dc = 0.25 * (e1 * e1 + e2 * e2);
      const mod = 0.5 * e1 * e2;
      const cPhi = Math.cos(phi);
      const sPhi = Math.sin(phi);

      const idx = rowOff + i;
      const baseNoise = idx * 4;
      const I0Clean = dc + mod * cPhi;
      obsIntensity[idx] = I0Clean;

      if (usePsiMode) {
        const I0 = Math.max(0, Math.min(1, I0Clean + PSI_NOISE_TABLE[baseNoise]));
        const I1 = Math.max(0, Math.min(1, (dc - mod * sPhi) + PSI_NOISE_TABLE[baseNoise + 1]));
        const I2 = Math.max(0, Math.min(1, (dc - mod * cPhi) + PSI_NOISE_TABLE[baseNoise + 2]));
        const I3 = Math.max(0, Math.min(1, (dc + mod * sPhi) + PSI_NOISE_TABLE[baseNoise + 3]));
        // Classic 4-bucket PSI arctan formula: atan2(I3 - I1, I0 - I2)
        wrapped[idx] = Math.atan2(I3 - I1, I0 - I2);
      } else {
        wrapped[idx] = Math.atan2(sPhi, cPhi);
      }
    }
  }

  // 2D BFS Phase Unwrapping starting from center (half, half)
  const visited = new Uint8Array(total);
  const queue = new Int32Array(total);
  let head = 0, tail = 0;

  const startIdx = half * N + half;
  unwrapped[startIdx] = wrapped[startIdx];
  visited[startIdx] = 1;
  queue[tail++] = startIdx;

  while (head < tail) {
    const curr = queue[head++];
    const cx = curr % N;
    const cy = (curr - cx) / N;
    const baseW = wrapped[curr];
    const baseU = unwrapped[curr];

    for (let d = 0; d < 4; d++) {
      const nx = cx + (d === 0 ? -1 : d === 1 ? 1 : 0);
      const ny = cy + (d === 2 ? -1 : d === 3 ? 1 : 0);
      if (nx < 0 || nx >= N || ny < 0 || ny >= N) continue;
      const nIdx = ny * N + nx;
      if (visited[nIdx]) continue;

      let diff = wrapped[nIdx] - baseW;
      diff -= 2.0 * Math.PI * Math.round(diff / (2.0 * Math.PI));
      unwrapped[nIdx] = baseU + diff;
      visited[nIdx] = 1;
      queue[tail++] = nIdx;
    }
  }

  // Compute reconstructed intensity from unwrapped phase & calculate RMSE
  let minU = Infinity, maxU = -Infinity, sqErr = 0, count = 0;
  for (let j = 0; j < N; j++) {
    const v = -((j * invNm1) * 2.0 - 1.0) * 0.88;
    const v2 = v * v;
    const vy2 = (v - sy) * (v - sy);
    const rowOff = j * N;
    for (let i = 0; i < N; i++) {
      const u = ((i * invNm1) * 2.0 - 1.0) * 0.88;
      const idx = rowOff + i;
      const val = unwrapped[idx];
      if (val < minU) minU = val;
      if (val > maxU) maxU = val;

      const r2 = u * u + v2;
      const e1 = Math.exp(-r2 * invW2);
      const du = u - sx;
      const e2 = Math.exp(-(du * du + vy2) * invW2);
      const rInt = 0.25 * (e1 * e1 + e2 * e2 + 2.0 * e1 * e2 * Math.cos(val));
      reconIntensity[idx] = rInt;

      if (r2 <= 0.72) {
        const err = rInt - obsIntensity[idx];
        sqErr += err * err;
        count++;
      }
    }
  }

  reconBuffers.minOpdWaves = minU / (2.0 * Math.PI);
  reconBuffers.maxOpdWaves = maxU / (2.0 * Math.PI);
  reconBuffers.phaseSpanRad = maxU - minU;
  reconBuffers.rmse = count > 0 ? Math.sqrt(sqErr / count) : 0;
}

// Precomputed 256-entry perceptual scientific colormap LUT for fast 2D canvas rendering
const COLORMAP_LUT = new Uint8Array(256 * 3);
for (let k = 0; k < 256; k++) {
  const x = k / 255;
  COLORMAP_LUT[k * 3]     = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 3))));
  COLORMAP_LUT[k * 3 + 1] = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 2))));
  COLORMAP_LUT[k * 3 + 2] = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 1))));
}

function scientificColormap(t) {
  const idx = Math.max(0, Math.min(255, Math.round(t * 255))) * 3;
  return [COLORMAP_LUT[idx], COLORMAP_LUT[idx + 1], COLORMAP_LUT[idx + 2]];
}

// =========================================================================
// 3. 2D INTERACTIVE MICHELSON INTERFEROMETER OPTICAL BENCH
// =========================================================================
const benchContainer = document.getElementById('bench-2d-container');
const benchCanvas = document.getElementById('bench-2d-canvas');
const b2dCtx = benchCanvas.getContext('2d');

const view2D = {
  zoom: 1.0,
  panX: 0,
  panY: 0,
  dragging: false,
  lastX: 0,
  lastY: 0
};

function drawArrowRay(ctx, x1, y1, x2, y2, color, width = 2.6, dashed = false) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 2) return;
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = 'round';
  if (dashed) ctx.setLineDash([7, 5]);
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.setLineDash([]);

  const mx = x1 + dx * 0.55;
  const my = y1 + dy * 0.55;
  const angle = Math.atan2(dy, dx);
  const head = 7.5;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(mx + Math.cos(angle) * head, my + Math.sin(angle) * head);
  ctx.lineTo(mx + Math.cos(angle + 2.45) * head * 0.78, my + Math.sin(angle + 2.45) * head * 0.78);
  ctx.lineTo(mx + Math.cos(angle - 2.45) * head * 0.78, my + Math.sin(angle - 2.45) * head * 0.78);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

const BENCH_2D_W = 700;
const BENCH_2D_H = 500;

function get2DBenchScale(cw, ch) {
  const pad = cw < 520 ? 4 : 14;
  return Math.min((cw - pad) / BENCH_2D_W, (ch - pad) / BENCH_2D_H) * view2D.zoom;
}

function clamp2DBenchPan(cw, ch) {
  if (view2D.zoom <= 1.001 || cw <= 1 || ch <= 1) {
    view2D.panX = 0;
    view2D.panY = 0;
    return;
  }
  const scale = get2DBenchScale(cw, ch);
  const maxPanX = Math.max(0, (BENCH_2D_W * scale - cw) * 0.5);
  const maxPanY = Math.max(0, (BENCH_2D_H * scale - ch) * 0.5);
  view2D.panX = Math.max(-maxPanX, Math.min(maxPanX, view2D.panX));
  view2D.panY = Math.max(-maxPanY, Math.min(maxPanY, view2D.panY));
}

function render2DOpticalBench() {
  if (!benchCanvas || !b2dCtx) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = benchCanvas.width / dpr;
  const ch = benchCanvas.height / dpr;
  if (cw <= 1 || ch <= 1) return;

  b2dCtx.save();
  b2dCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

  b2dCtx.fillStyle = '#f1f5f9';
  b2dCtx.fillRect(0, 0, cw, ch);

  const VW = BENCH_2D_W;
  const VH = BENCH_2D_H;
  const scale = get2DBenchScale(cw, ch);
  clamp2DBenchPan(cw, ch);
  const originX = cw * 0.5 + view2D.panX - (VW * 0.5) * scale;
  const originY = ch * 0.5 + view2D.panY - (VH * 0.5) * scale;

  b2dCtx.translate(originX, originY);
  b2dCtx.scale(scale, scale);

  // Full-bleed tapped optical breadboard mounting grid (no inner boxed frame)
  const visLeft = -originX / scale;
  const visTop = -originY / scale;
  const visRight = visLeft + cw / scale;
  const visBottom = visTop + ch / scale;
  const gridStep = 36;
  const gxStart = Math.floor(visLeft / gridStep) * gridStep;
  const gyStart = Math.floor(visTop / gridStep) * gridStep;
  b2dCtx.fillStyle = 'rgba(100, 116, 139, 0.25)';
  for (let gx = gxStart; gx <= visRight + gridStep; gx += gridStep) {
    for (let gy = gyStart; gy <= visBottom + gridStep; gy += gridStep) {
      b2dCtx.beginPath();
      b2dCtx.arc(gx, gy, 1.8, 0, Math.PI * 2);
      b2dCtx.fill();
    }
  }

  const BS_X = 310;
  const BS_Y = 215;
  const LASER_OUT_X = 132;
  const M1_BASE_X = 558;
  const m1ShiftPx = state.dispUm * 1.15;
  const M1_FACE_X = M1_BASE_X + m1ShiftPx;
  const M2_Y = 60;
  const SCREEN_Y = 360;

  const [cr, cg, cb] = wavelengthToRGB(state.lambdaNm);
  const beamCss = `rgb(${Math.round(cr * 255)}, ${Math.round(cg * 255)}, ${Math.round(cb * 255)})`;
  const beamSoft = `rgba(${Math.round(cr * 255)}, ${Math.round(cg * 255)}, ${Math.round(cb * 255)}, 0.14)`;

  if (state.showRays) {
    b2dCtx.fillStyle = beamSoft;
    b2dCtx.beginPath();
    b2dCtx.moveTo(BS_X - 8, BS_Y + 26);
    b2dCtx.lineTo(BS_X + 8, BS_Y + 26);
    b2dCtx.lineTo(BS_X + 64, SCREEN_Y - 4);
    b2dCtx.lineTo(BS_X - 64, SCREEN_Y - 4);
    b2dCtx.closePath();
    b2dCtx.fill();
  }

  // Faint optical axis guides
  b2dCtx.strokeStyle = 'rgba(148, 163, 184, 0.4)';
  b2dCtx.lineWidth = 1;
  b2dCtx.setLineDash([4, 4]);
  b2dCtx.beginPath();
  b2dCtx.moveTo(LASER_OUT_X, BS_Y); b2dCtx.lineTo(M1_BASE_X + 42, BS_Y);
  b2dCtx.moveTo(BS_X, M2_Y); b2dCtx.lineTo(BS_X, SCREEN_Y);
  b2dCtx.stroke();
  b2dCtx.setLineDash([]);

  // Dynamic 2D Laser Rays
  if (state.showRays) {
    drawArrowRay(b2dCtx, LASER_OUT_X, BS_Y, BS_X - 6, BS_Y, beamCss, 3.0);
    drawArrowRay(b2dCtx, BS_X + 6, BS_Y - 3, M1_FACE_X, BS_Y - 3, beamCss, 2.3);
    drawArrowRay(b2dCtx, M1_FACE_X, BS_Y + 3, BS_X + 6, BS_Y + 3, beamCss, 2.3);
    drawArrowRay(b2dCtx, BS_X - 2, BS_Y + 6, BS_X - 2, SCREEN_Y - 5, beamCss, 2.3);

    drawArrowRay(b2dCtx, BS_X - 4, BS_Y - 6, BS_X - 4, M2_Y + 7, beamCss, 2.3);
    const tiltXRadVisual = state.tiltX * 0.045;
    const deflPx = Math.max(-72, Math.min(72, Math.tan(tiltXRadVisual * 2.0) * (SCREEN_Y - M2_Y)));
    const hasYDefl = Math.abs(state.tiltY) > 0.15;
    const bsRetX = BS_X + deflPx * 0.48;
    const scrHitX = BS_X + deflPx;
    drawArrowRay(b2dCtx, BS_X + 2, M2_Y + 7, bsRetX, BS_Y - 4, beamCss, 2.2, Math.abs(deflPx) > 4 || hasYDefl);
    drawArrowRay(b2dCtx, bsRetX, BS_Y + 4, scrHitX, SCREEN_Y - 5, beamCss, 2.2, Math.abs(deflPx) > 4 || hasYDefl);
    if (hasYDefl) {
      // Out-of-plane Y-axis tilt beam elevation cue (parallel ghost ray, zero horizontal X bend)
      const yCueShift = Math.max(-8, Math.min(8, state.tiltY * 2.4));
      b2dCtx.save();
      b2dCtx.strokeStyle = beamCss;
      b2dCtx.globalAlpha = 0.45;
      b2dCtx.lineWidth = 1.6;
      b2dCtx.setLineDash([3, 3]);
      b2dCtx.beginPath();
      b2dCtx.moveTo(BS_X + 2 + yCueShift, M2_Y + 7);
      b2dCtx.lineTo(scrHitX + yCueShift, SCREEN_Y - 5);
      b2dCtx.stroke();
      b2dCtx.restore();
    }
  }

  // 1) Tunable Laser Source
  b2dCtx.fillStyle = '#1e293b';
  b2dCtx.strokeStyle = '#0f172a';
  b2dCtx.lineWidth = 1.6;
  b2dCtx.beginPath();
  b2dCtx.roundRect(20, BS_Y - 24, 102, 48, 8);
  b2dCtx.fill();
  b2dCtx.stroke();
  b2dCtx.fillStyle = '#334155';
  b2dCtx.fillRect(122, BS_Y - 10, 10, 20);
  b2dCtx.fillStyle = state.showRays ? beamCss : '#64748b';
  b2dCtx.beginPath();
  b2dCtx.arc(131, BS_Y, 4.5, 0, Math.PI * 2);
  b2dCtx.fill();
  b2dCtx.fillStyle = '#f8fafc';
  b2dCtx.font = 'bold 12px system-ui, sans-serif';
  b2dCtx.textAlign = 'center';
  b2dCtx.fillText('LASER', 71, BS_Y - 3);
  b2dCtx.fillStyle = '#94a3b8';
  b2dCtx.font = '11px monospace';
  b2dCtx.fillText(`${state.lambdaNm.toFixed(1)} nm`, 71, BS_Y + 14);

  // 2) 50:50 Beam Splitter
  b2dCtx.save();
  b2dCtx.translate(BS_X, BS_Y);
  b2dCtx.rotate(-Math.PI / 4);
  b2dCtx.fillStyle = 'rgba(56, 189, 248, 0.22)';
  b2dCtx.strokeStyle = '#0284c7';
  b2dCtx.lineWidth = 2;
  b2dCtx.fillRect(-34, -8, 68, 16);
  b2dCtx.strokeRect(-34, -8, 68, 16);
  b2dCtx.strokeStyle = '#0369a1';
  b2dCtx.lineWidth = 2.4;
  b2dCtx.beginPath();
  b2dCtx.moveTo(-32, 0); b2dCtx.lineTo(32, 0);
  b2dCtx.stroke();
  b2dCtx.restore();
  b2dCtx.fillStyle = '#0f172a';
  b2dCtx.font = 'bold 11.5px system-ui, sans-serif';
  b2dCtx.textAlign = 'right';
  b2dCtx.fillText('Beam Splitter (50:50)', BS_X - 38, BS_Y - 26);

  // 3) Compensator Plate
  const COMP_X = 410;
  b2dCtx.save();
  b2dCtx.translate(COMP_X, BS_Y);
  b2dCtx.rotate(-Math.PI / 4);
  b2dCtx.fillStyle = 'rgba(148, 163, 184, 0.24)';
  b2dCtx.strokeStyle = '#475569';
  b2dCtx.lineWidth = 1.6;
  b2dCtx.fillRect(-30, -5, 60, 10);
  b2dCtx.strokeRect(-30, -5, 60, 10);
  b2dCtx.restore();
  b2dCtx.fillStyle = '#334155';
  b2dCtx.font = '600 11px system-ui, sans-serif';
  b2dCtx.textAlign = 'center';
  b2dCtx.fillText('Compensator', COMP_X, BS_Y - 36);

  // 4) Movable Mirror M1 + Micrometer Translation Stage
  b2dCtx.fillStyle = '#cbd5e1';
  b2dCtx.fillRect(M1_BASE_X - 38, BS_Y + 38, 112, 10);
  b2dCtx.strokeStyle = '#64748b';
  b2dCtx.lineWidth = 1;
  for (let t = -20; t <= 20; t += 10) {
    const tx = M1_BASE_X + t * 1.15;
    b2dCtx.beginPath();
    b2dCtx.moveTo(tx, BS_Y + 38);
    b2dCtx.lineTo(tx, BS_Y + (t === 0 ? 52 : 47));
    b2dCtx.stroke();
  }
  b2dCtx.fillStyle = '#475569';
  b2dCtx.fillRect(M1_FACE_X + 18, BS_Y - 8, 42, 16);
  b2dCtx.fillStyle = '#d97706';
  b2dCtx.fillRect(M1_FACE_X + 58, BS_Y - 11, 20, 22);
  b2dCtx.fillStyle = '#1e293b';
  b2dCtx.fillRect(M1_FACE_X, BS_Y - 36, 18, 72);
  b2dCtx.fillStyle = '#e2e8f0';
  b2dCtx.strokeStyle = '#0284c7';
  b2dCtx.lineWidth = 1.6;
  b2dCtx.fillRect(M1_FACE_X - 6, BS_Y - 34, 6, 68);
  b2dCtx.strokeRect(M1_FACE_X - 6, BS_Y - 34, 6, 68);

  b2dCtx.fillStyle = '#0f172a';
  b2dCtx.font = 'bold 12px system-ui, sans-serif';
  b2dCtx.textAlign = 'center';
  b2dCtx.fillText('Movable Mirror M₁', M1_BASE_X + 10, BS_Y - 52);
  b2dCtx.fillStyle = '#0284c7';
  b2dCtx.font = 'bold 11.5px monospace';
  b2dCtx.fillText(`Δd = ${state.dispUm.toFixed(3)} μm`, M1_BASE_X + 10, BS_Y + 70);

  // 5) Fixed Mirror M2 + Kinematic Tilt Mount
  b2dCtx.fillStyle = '#1e293b';
  b2dCtx.fillRect(BS_X - 46, M2_Y - 26, 92, 12);
  b2dCtx.fillStyle = '#d97706';
  b2dCtx.fillRect(BS_X - 38, M2_Y - 34, 12, 8);
  b2dCtx.fillRect(BS_X + 26, M2_Y - 34, 12, 8);

  // Only Tilt X rotates M2 in-plane (left/right X deflection); Tilt Y tilts out-of-plane (vertical foreshortening)
  const m2TiltXAngle = state.tiltX * 0.045;
  const m2TiltYScale = Math.max(0.42, 1.0 - Math.abs(state.tiltY) * 0.16);
  const m2TiltYShift = state.tiltY * 1.4;
  b2dCtx.save();
  b2dCtx.translate(BS_X, M2_Y + m2TiltYShift);
  b2dCtx.rotate(m2TiltXAngle);
  b2dCtx.scale(1, m2TiltYScale);
  b2dCtx.fillStyle = '#334155';
  b2dCtx.fillRect(-38, -8, 76, 10);
  b2dCtx.fillStyle = '#e2e8f0';
  b2dCtx.strokeStyle = Math.hypot(state.tiltX, state.tiltY) <= 0.20 ? '#059669' : '#dc2626';
  b2dCtx.lineWidth = 1.8;
  b2dCtx.fillRect(-36, 2, 72, 6);
  b2dCtx.strokeRect(-36, 2, 72, 6);
  if (Math.abs(state.tiltY) > 0.15) {
    // Visual out-of-plane bevel cue showing top/bottom Y-axis pitch direction
    b2dCtx.fillStyle = state.tiltY > 0 ? 'rgba(217, 119, 6, 0.85)' : 'rgba(2, 132, 199, 0.85)';
    b2dCtx.fillRect(-36, state.tiltY > 0 ? -8 : 8, 72, 2.5);
  }
  b2dCtx.restore();

  b2dCtx.fillStyle = '#0f172a';
  b2dCtx.font = 'bold 12px system-ui, sans-serif';
  b2dCtx.textAlign = 'left';
  b2dCtx.fillText('Fixed Mirror M₂ (Tilt Mount)', BS_X + 58, M2_Y - 6);
  b2dCtx.fillStyle = Math.hypot(state.tiltX, state.tiltY) <= 0.20 ? '#059669' : '#dc2626';
  b2dCtx.font = 'bold 11px monospace';
  b2dCtx.fillText(`Tilt: (${state.tiltX.toFixed(2)}, ${state.tiltY.toFixed(2)}) mrad`, BS_X + 58, M2_Y + 12);

  // 6) Observation Screen + Live Embedded Fringe View
  b2dCtx.fillStyle = '#0f172a';
  b2dCtx.beginPath();
  b2dCtx.roundRect(BS_X - 78, SCREEN_Y - 4, 156, 10, 4);
  b2dCtx.fill();

  const detSize = 96;
  const detX = BS_X - detSize * 0.5;
  const detY = SCREEN_Y + 12;
  b2dCtx.fillStyle = '#050811';
  b2dCtx.strokeStyle = '#334155';
  b2dCtx.lineWidth = 2;
  b2dCtx.beginPath();
  b2dCtx.roundRect(detX - 3, detY - 3, detSize + 6, detSize + 6, 8);
  b2dCtx.fill();
  b2dCtx.stroke();
  if (fringeCanvas) {
    b2dCtx.drawImage(fringeCanvas, detX, detY, detSize, detSize);
  }

  b2dCtx.fillStyle = '#0f172a';
  b2dCtx.font = 'bold 12px system-ui, sans-serif';
  b2dCtx.textAlign = 'left';
  b2dCtx.fillText('Observation Screen', detX + detSize + 18, detY + 26);
  const m = getLabMetrics();
  b2dCtx.fillStyle = !state.showRays ? '#d97706' : (m.status === 'ALIGNED' ? '#059669' : (m.status === 'NEAR ALIGN' ? '#d97706' : '#dc2626'));
  b2dCtx.font = 'bold 11.5px monospace';
  b2dCtx.fillText(!state.showRays ? 'RAYS OFF' : `${m.status} • V=${m.visibility.toFixed(2)}`, detX + detSize + 18, detY + 46);
  b2dCtx.fillStyle = '#475569';
  b2dCtx.font = '11px monospace';
  b2dCtx.fillText(`Rings N = ${state.showRays ? m.ringCount.toFixed(2) : '0.00'} | I₀ = ${state.showRays ? m.centerIntensity.toFixed(2) : '0.00'}`, detX + detSize + 18, detY + 66);

  b2dCtx.restore();

  // Fixed overlay hint pill (screen coordinates)
  b2dCtx.save();
  b2dCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const compactHint = cw < 520;
  const canDrag = view2D.zoom > 1.001;
  const hintTxt = compactHint
    ? (canDrag ? `2-Finger Drag • Zoom: ${(view2D.zoom * 100).toFixed(0)}%` : `2D Bench • Zoom: ${(view2D.zoom * 100).toFixed(0)}%`)
    : (canDrag ? `2D Optical Bench • Drag / 2-Finger Pan • Zoom: ${(view2D.zoom * 100).toFixed(0)}%` : `2D Optical Bench • Zoom: ${(view2D.zoom * 100).toFixed(0)}%`);
  const pillW = compactHint ? (canDrag ? 174 : 142) : (canDrag ? 314 : 196);
  const pillH = compactHint ? 18 : 22;
  const pillY = ch - pillH - 6;
  b2dCtx.fillStyle = 'rgba(255, 255, 255, 0.9)';
  b2dCtx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
  b2dCtx.lineWidth = 1;
  b2dCtx.beginPath();
  b2dCtx.roundRect(10, pillY, pillW, pillH, 6);
  b2dCtx.fill();
  b2dCtx.stroke();
  b2dCtx.fillStyle = '#475569';
  b2dCtx.font = compactHint ? '600 9.5px system-ui, sans-serif' : '600 11px system-ui, sans-serif';
  b2dCtx.textAlign = 'left';
  b2dCtx.fillText(hintTxt, 18, pillY + (compactHint ? 12.5 : 15));
  b2dCtx.restore();
}

let activeTouchMid = null;

function getTouchMidpoint(touches) {
  return {
    x: (touches[0].clientX + touches[1].clientX) * 0.5,
    y: (touches[0].clientY + touches[1].clientY) * 0.5
  };
}

function sync2DBenchInteractionMode() {
  const canDrag = view2D.zoom > 1.001;
  if (!canDrag) {
    view2D.panX = 0;
    view2D.panY = 0;
    view2D.dragging = false;
    activeTouchMid = null;
  } else if (benchCanvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    clamp2DBenchPan(benchCanvas.width / dpr, benchCanvas.height / dpr);
  }
  if (benchCanvas) {
    benchCanvas.style.cursor = canDrag ? (view2D.dragging ? 'grabbing' : 'grab') : 'default';
  }
  if (benchContainer) {
    benchContainer.style.touchAction = canDrag ? 'pan-y' : 'auto';
  }
}

// 2D Canvas Pan: Active Only When Zoomed > 100% (Mouse Drag or 2-Finger Touch Drag)
if (benchCanvas) {
  sync2DBenchInteractionMode();
  benchCanvas.addEventListener('pointerdown', e => {
    if (e.pointerType === 'touch' || view2D.zoom <= 1.001) return;
    view2D.dragging = true;
    view2D.lastX = e.clientX;
    view2D.lastY = e.clientY;
    benchCanvas.style.cursor = 'grabbing';
    if (benchCanvas.setPointerCapture) {
      try { benchCanvas.setPointerCapture(e.pointerId); } catch {}
    }
  });
  benchCanvas.addEventListener('pointermove', e => {
    if (e.pointerType === 'touch' || !view2D.dragging || view2D.zoom <= 1.001) return;
    view2D.panX += e.clientX - view2D.lastX;
    view2D.panY += e.clientY - view2D.lastY;
    view2D.lastX = e.clientX;
    view2D.lastY = e.clientY;
    render2DOpticalBench();
  });
  const endPan = () => {
    view2D.dragging = false;
    sync2DBenchInteractionMode();
  };
  benchCanvas.addEventListener('pointerup', endPan);
  benchCanvas.addEventListener('pointercancel', endPan);

  benchCanvas.addEventListener('touchstart', e => {
    if (view2D.zoom > 1.001 && e.touches.length === 2) {
      if (e.cancelable) e.preventDefault();
      activeTouchMid = getTouchMidpoint(e.touches);
    } else {
      activeTouchMid = null;
    }
  }, { passive: false });

  benchCanvas.addEventListener('touchmove', e => {
    if (view2D.zoom > 1.001 && e.touches.length === 2) {
      if (e.cancelable) e.preventDefault();
      const mid = getTouchMidpoint(e.touches);
      if (activeTouchMid) {
        view2D.panX += mid.x - activeTouchMid.x;
        view2D.panY += mid.y - activeTouchMid.y;
        render2DOpticalBench();
      }
      activeTouchMid = mid;
    } else {
      activeTouchMid = null;
    }
  }, { passive: false });

  const endTouchPan = e => {
    if (!e.touches || e.touches.length !== 2) {
      activeTouchMid = null;
    }
  };
  benchCanvas.addEventListener('touchend', endTouchPan);
  benchCanvas.addEventListener('touchcancel', endTouchPan);

  benchCanvas.addEventListener('dblclick', () => {
    view2D.zoom = 1.0;
    sync2DBenchInteractionMode();
    render2DOpticalBench();
  });
}

// =========================================================================
// 4. 2D CANVASES (FRINGE DETECTOR, RECONSTRUCTION, 1D PROFILE)
// =========================================================================
const fringeCanvas = document.getElementById('canvas-fringe');
const fCtx = fringeCanvas.getContext('2d');
const fImg = fCtx.createImageData(fringeCanvas.width, fringeCanvas.height);

const reconCanvas = document.getElementById('canvas-recon');
const rCtx = reconCanvas.getContext('2d');
const rImg = rCtx.createImageData(reconCanvas.width, reconCanvas.height);

const profCanvas = document.getElementById('canvas-profile');
const pCtx = profCanvas.getContext('2d');

function render2DFringeCanvas() {
  const w = fringeCanvas.width;
  const h = fringeCanvas.height;
  if (!state.showRays) {
    fCtx.fillStyle = '#050811';
    fCtx.fillRect(0, 0, w, h);
    fCtx.fillStyle = '#fbbf24';
    fCtx.font = 'bold 13px system-ui, sans-serif';
    fCtx.textAlign = 'center';
    fCtx.fillText('LASER RAYS OFF', w / 2, h / 2 - 8);
    fCtx.fillStyle = '#94a3b8';
    fCtx.font = '11px system-ui, sans-serif';
    fCtx.fillText('Turn Rays: ON to measure', w / 2, h / 2 + 12);
    fCtx.textAlign = 'left';
    return;
  }
  const data = fImg.data;
  const [cr, cg, cb] = wavelengthToRGB(state.lambdaNm);
  const cr255 = cr * 255;
  const cg255 = cg * 255;
  const cb255 = cb * 255;
  const lambdaUm = state.lambdaNm * 0.001;
  const twoPiOverLambda = (2.0 * Math.PI) / lambdaUm;
  const invW2 = 1.0 / (W_BEAM * W_BEAM);
  const tan2 = TAN_THETA_MAX * TAN_THETA_MAX;
  const twoDisp = 2.0 * state.dispUm;
  const tiltXUm = state.tiltX * 1e-3 * TILT_W_UM;
  const tiltYUm = state.tiltY * 1e-3 * TILT_W_UM;
  const sx = state.tiltX * SPOT_SHIFT_PER_MRAD;
  const sy = state.tiltY * SPOT_SHIFT_PER_MRAD;
  const invWm1 = 1.0 / (w - 1);
  const invHm1 = 1.0 / (h - 1);

  for (let py = 0; py < h; py++) {
    const v = -((py * invHm1) * 2.0 - 1.0);
    const v2 = v * v;
    const vy2 = (v - sy) * (v - sy);
    const opdTiltY = 2.0 * v * tiltYUm;
    const rowIdx = py * w;

    for (let px = 0; px < w; px++) {
      const u = (px * invWm1) * 2.0 - 1.0;
      const r2 = u * u + v2;
      const idx = (rowIdx + px) * 4;
      if (r2 > 0.96) {
        data[idx] = 8; data[idx + 1] = 12; data[idx + 2] = 20; data[idx + 3] = 255;
        continue;
      }
      const cosTheta = 1.0 / Math.sqrt(1.0 + r2 * tan2);
      const phi = twoPiOverLambda * (twoDisp * cosTheta + 2.0 * u * tiltXUm + opdTiltY);
      const e1 = Math.exp(-r2 * invW2);
      const du = u - sx;
      const e2 = Math.exp(-(du * du + vy2) * invW2);
      const intensity = 0.25 * (e1 * e1 + e2 * e2 + 2.0 * e1 * e2 * Math.cos(phi));
      const lum = 0.04 + 1.05 * intensity;
      const rVal = cr255 * lum;
      const gVal = cg255 * lum;
      const bVal = cb255 * lum;
      data[idx]     = rVal > 255 ? 255 : (rVal + 0.5) | 0;
      data[idx + 1] = gVal > 255 ? 255 : (gVal + 0.5) | 0;
      data[idx + 2] = bVal > 255 ? 255 : (bVal + 0.5) | 0;
      data[idx + 3] = 255;
    }
  }
  fCtx.putImageData(fImg, 0, 0);

  // Subtle crosshair overlay & M2 beam offset marker
  fCtx.strokeStyle = 'rgba(255,255,255,0.22)';
  fCtx.lineWidth = 1;
  fCtx.beginPath();
  fCtx.moveTo(w / 2, 6); fCtx.lineTo(w / 2, h - 6);
  fCtx.moveTo(6, h / 2); fCtx.lineTo(w - 6, h / 2);
  fCtx.stroke();

  const sxPx = ((state.tiltX * SPOT_SHIFT_PER_MRAD) * 0.5 + 0.5) * w;
  const syPx = (-(state.tiltY * SPOT_SHIFT_PER_MRAD) * 0.5 + 0.5) * h;
  const alignedAxis = Math.hypot(state.tiltX, state.tiltY) <= 0.20;
  fCtx.strokeStyle = alignedAxis ? 'rgba(52, 211, 153, 0.85)' : 'rgba(248, 113, 113, 0.9)';
  fCtx.lineWidth = 1.5;
  fCtx.beginPath();
  fCtx.arc(sxPx, syPx, 5, 0, Math.PI * 2);
  fCtx.stroke();
}

function render2DReconstructionCanvas() {
  const w = reconCanvas.width;
  const h = reconCanvas.height;
  if (!state.showRays) {
    rCtx.fillStyle = '#050811';
    rCtx.fillRect(0, 0, w, h);
    rCtx.fillStyle = '#94a3b8';
    rCtx.font = 'bold 12px system-ui, sans-serif';
    rCtx.textAlign = 'center';
    rCtx.fillText('NO SIGNAL', w / 2, h / 2 - 6);
    rCtx.font = '11px system-ui, sans-serif';
    rCtx.fillText('Rays OFF', w / 2, h / 2 + 12);
    rCtx.textAlign = 'left';
    return;
  }
  const data = rImg.data;
  const N = GRID_N;
  const { wrapped, unwrapped, reconIntensity } = reconBuffers;
  const [cr, cg, cb] = wavelengthToRGB(state.lambdaNm);

  // Find unwrapped min/max for normalization
  let minU = Infinity, maxU = -Infinity;
  for (let k = 0; k < N * N; k++) {
    if (unwrapped[k] < minU) minU = unwrapped[k];
    if (unwrapped[k] > maxU) maxU = unwrapped[k];
  }
  const spanU = Math.max(1e-4, maxU - minU);

  for (let py = 0; py < h; py++) {
    const gy = Math.min(N - 1, Math.floor((py / h) * N));
    const v = -((py / (h - 1)) * 2.0 - 1.0);
    for (let px = 0; px < w; px++) {
      const gx = Math.min(N - 1, Math.floor((px / w) * N));
      const u = (px / (w - 1)) * 2.0 - 1.0;
      const idx = (py * w + px) * 4;
      const gIdx = gy * N + gx;

      if (u * u + v * v > 0.96) {
        data[idx] = 8; data[idx + 1] = 12; data[idx + 2] = 20; data[idx + 3] = 255;
        continue;
      }

      if (state.reconMode === 'wrapped') {
        const lutIdx = Math.max(0, Math.min(255, (((wrapped[gIdx] + Math.PI) / (2.0 * Math.PI)) * 255 + 0.5) | 0)) * 3;
        data[idx] = COLORMAP_LUT[lutIdx]; data[idx + 1] = COLORMAP_LUT[lutIdx + 1]; data[idx + 2] = COLORMAP_LUT[lutIdx + 2]; data[idx + 3] = 255;
      } else if (state.reconMode === 'unwrapped') {
        const lutIdx = Math.max(0, Math.min(255, (((unwrapped[gIdx] - minU) / spanU) * 255 + 0.5) | 0)) * 3;
        data[idx] = COLORMAP_LUT[lutIdx]; data[idx + 1] = COLORMAP_LUT[lutIdx + 1]; data[idx + 2] = COLORMAP_LUT[lutIdx + 2]; data[idx + 3] = 255;
      } else {
        const val = reconIntensity[gIdx];
        const lum = (0.04 + 1.05 * val) * 255;
        const rVal = cr * lum;
        const gVal = cg * lum;
        const bVal = cb * lum;
        data[idx]     = rVal > 255 ? 255 : (rVal + 0.5) | 0;
        data[idx + 1] = gVal > 255 ? 255 : (gVal + 0.5) | 0;
        data[idx + 2] = bVal > 255 ? 255 : (bVal + 0.5) | 0;
        data[idx + 3] = 255;
      }
    }
  }
  rCtx.putImageData(rImg, 0, 0);
}

function render1DProfileCanvas() {
  const w = profCanvas.width;
  const h = profCanvas.height;
  pCtx.fillStyle = '#050811';
  pCtx.fillRect(0, 0, w, h);

  const padL = 48;
  const padR = 56;
  const padT = 28;
  const padB = 38;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  // Plot frame & gridlines
  pCtx.strokeStyle = 'rgba(148,163,184,0.16)';
  pCtx.lineWidth = 1;
  [0, 0.25, 0.5, 0.75, 1].forEach(frac => {
    const gy = padT + (1 - frac) * plotH;
    pCtx.beginPath();
    pCtx.moveTo(padL, gy);
    pCtx.lineTo(padL + plotW, gy);
    pCtx.stroke();
  });
  [-1, -0.5, 0, 0.5, 1].forEach(nx => {
    const gx = padL + ((nx + 1) * 0.5) * plotW;
    pCtx.beginPath();
    pCtx.moveTo(gx, padT);
    pCtx.lineTo(gx, padT + plotH);
    pCtx.stroke();
  });

  // Axes border
  pCtx.strokeStyle = 'rgba(148,163,184,0.45)';
  pCtx.strokeRect(padL, padT, plotW, plotH);

  // Left Y-axis labels: Intensity I(x)
  pCtx.fillStyle = '#94a3b8';
  pCtx.font = '10px monospace';
  pCtx.textAlign = 'right';
  pCtx.fillText('1.0', padL - 5, padT + 4);
  pCtx.fillText('0.5', padL - 5, padT + plotH * 0.5 + 3);
  pCtx.fillText('0.0', padL - 5, padT + plotH + 3);

  // X-axis ticks & title
  pCtx.textAlign = 'center';
  [[-1, '-1.0'], [-0.5, '-0.5'], [0, '0 (Ctr)'], [0.5, '+0.5'], [1, '+1.0']].forEach(([nx, lbl]) => {
    const gx = padL + ((nx + 1) * 0.5) * plotW;
    pCtx.fillText(lbl, gx, padT + plotH + 13);
  });
  pCtx.fillStyle = '#cbd5e1';
  pCtx.font = '10.5px system-ui, sans-serif';
  pCtx.fillText('Normalized Screen Position (x / R) — Horizontal Center Slice (y = 0)', padL + plotW * 0.5, h - 5);

  // Left & Right Axis Titles
  pCtx.save();
  pCtx.translate(11, padT + plotH * 0.5);
  pCtx.rotate(-Math.PI / 2);
  pCtx.fillStyle = '#e2e8f0';
  pCtx.font = '10px system-ui, sans-serif';
  pCtx.textAlign = 'center';
  pCtx.fillText('Intensity I(x)', 0, 0);
  pCtx.restore();

  pCtx.save();
  pCtx.translate(w - 10, padT + plotH * 0.5);
  pCtx.rotate(-Math.PI / 2);
  pCtx.fillStyle = '#38bdf8';
  pCtx.font = '10px system-ui, sans-serif';
  pCtx.textAlign = 'center';
  pCtx.fillText('Phase φ(x) rad', 0, 0);
  pCtx.restore();

  if (!state.showRays) {
    pCtx.fillStyle = '#fbbf24';
    pCtx.font = 'bold 12px system-ui, sans-serif';
    pCtx.textAlign = 'center';
    pCtx.fillText('Laser Rays OFF — Turn Rays: ON to plot I(x) & φ(x)', padL + plotW * 0.5, padT + plotH * 0.5);
    pCtx.textAlign = 'left';
    return;
  }

  const [cr, cg, cb] = wavelengthToRGB(state.lambdaNm);
  const beamRgb = `rgb(${Math.round(cr * 255)}, ${Math.round(cg * 255)}, ${Math.round(cb * 255)})`;

  // Top Legend inside graph header
  pCtx.textAlign = 'left';
  pCtx.strokeStyle = beamRgb;
  pCtx.lineWidth = 2.2;
  pCtx.beginPath();
  pCtx.moveTo(padL, 12); pCtx.lineTo(padL + 18, 12);
  pCtx.stroke();
  pCtx.fillStyle = '#f1f5f9';
  pCtx.font = '10.5px system-ui, sans-serif';
  pCtx.fillText('Intensity I(x)', padL + 22, 15);

  pCtx.strokeStyle = '#38bdf8';
  pCtx.lineWidth = 1.8;
  pCtx.setLineDash([4, 3]);
  pCtx.beginPath();
  pCtx.moveTo(padL + 115, 12); pCtx.lineTo(padL + 133, 12);
  pCtx.stroke();
  pCtx.setLineDash([]);
  pCtx.fillStyle = '#7dd3fc';
  pCtx.fillText('Unwrapped Phase φ(x)', padL + 137, 15);

  // Plot Intensity I(x) at y = 0
  pCtx.strokeStyle = beamRgb;
  pCtx.lineWidth = 2.1;
  pCtx.beginPath();
  for (let i = 0; i <= 180; i++) {
    const frac = i / 180;
    const u = (frac * 2.0 - 1.0) * 0.88;
    const { intensity } = computeOpticsAt(u, 0);
    const px = padL + frac * plotW;
    const py = padT + (1 - Math.max(0, Math.min(1, intensity))) * plotH;
    if (i === 0) pCtx.moveTo(px, py); else pCtx.lineTo(px, py);
  }
  pCtx.stroke();

  // Plot Unwrapped Phase slice along center row
  const N = GRID_N;
  const midRow = ((N - 1) / 2) * N;
  let minR = Infinity, maxR = -Infinity;
  for (let i = 0; i < N; i++) {
    const val = reconBuffers.unwrapped[midRow + i];
    if (val < minR) minR = val;
    if (val > maxR) maxR = val;
  }
  const span = Math.max(1e-3, maxR - minR);

  // Right Y-axis phase labels
  pCtx.fillStyle = '#38bdf8';
  pCtx.font = '9.5px monospace';
  pCtx.textAlign = 'left';
  pCtx.fillText(maxR.toFixed(1), padL + plotW + 4, padT + 4);
  pCtx.fillText(((minR + maxR) * 0.5).toFixed(1), padL + plotW + 4, padT + plotH * 0.5 + 3);
  pCtx.fillText(minR.toFixed(1), padL + plotW + 4, padT + plotH + 3);

  pCtx.strokeStyle = '#38bdf8';
  pCtx.lineWidth = 1.7;
  pCtx.setLineDash([4, 3]);
  pCtx.beginPath();
  for (let i = 0; i < N; i++) {
    const px = padL + (i / (N - 1)) * plotW;
    const norm = (reconBuffers.unwrapped[midRow + i] - minR) / span;
    const py = padT + (1 - norm) * plotH;
    if (i === 0) pCtx.moveTo(px, py); else pCtx.lineTo(px, py);
  }
  pCtx.stroke();
  pCtx.setLineDash([]);

  // Center I0 marker dot
  const centerRes = computeOpticsAt(0, 0);
  const cx = padL + plotW * 0.5;
  const cy = padT + (1 - centerRes.intensity) * plotH;
  pCtx.fillStyle = '#ffffff';
  pCtx.beginPath();
  pCtx.arc(cx, cy, 3.2, 0, Math.PI * 2);
  pCtx.fill();
  pCtx.fillStyle = '#fde68a';
  pCtx.font = '10px monospace';
  pCtx.textAlign = 'right';
  pCtx.fillText(`I₀=${centerRes.intensity.toFixed(2)}`, w - padR - 4, 15);
  pCtx.textAlign = 'left';
}

// =========================================================================
// 5. SYNCHRONIZATION: 2D OPTICS + UI + RECONSTRUCTION
// =========================================================================
function syncAll(usePSI = false) {
  // Update UI Readouts with per-axis alignment feedback
  const txEl = document.getElementById('val-tilt-x');
  const tyEl = document.getElementById('val-tilt-y');
  const formatAxis = (el, val) => {
    const av = Math.abs(val);
    if (av <= 0.14) {
      el.textContent = `${val.toFixed(2)} mrad ✓`;
      el.style.color = 'var(--good)';
    } else if (av <= 0.45) {
      el.textContent = `${val.toFixed(2)} mrad (near 0)`;
      el.style.color = 'var(--warn)';
    } else {
      el.textContent = `${val.toFixed(2)} mrad (set → 0)`;
      el.style.color = 'var(--bad)';
    }
  };
  formatAxis(txEl, state.tiltX);
  formatAxis(tyEl, state.tiltY);
  document.getElementById('val-disp').textContent = `${state.dispUm.toFixed(3)} μm`;
  document.getElementById('val-lambda').textContent = `${state.lambdaNm.toFixed(1)} nm`;

  document.getElementById('slider-tilt-x').value = state.tiltX;
  document.getElementById('slider-tilt-y').value = state.tiltY;
  document.getElementById('slider-disp').value = state.dispUm;
  document.getElementById('slider-lambda').value = state.lambdaNm;

  const m = getLabMetrics();
  const alignDot = document.getElementById('align-dot');
  const alignText = document.getElementById('align-text');
  const visPct = (m.visibility * 100).toFixed(1);
  if (!state.showRays) {
    alignText.textContent = 'RAYS OFF • Turn Rays ON';
    alignDot.style.background = 'var(--warn)';
  } else {
    alignText.textContent = `${m.status} • ${visPct}% Vis`;
    alignDot.style.background = m.status === 'ALIGNED' ? 'var(--good)' : (m.status === 'NEAR ALIGN' ? 'var(--warn)' : 'var(--bad)');
  }
  document.getElementById('opd-pill').textContent = `OPD₀: ${(2 * state.dispUm).toFixed(2)} μm (${m.centerOrder.toFixed(2)} λ)`;

  // Run Phase & Fringe Reconstruction (always evaluate 4-Step PSI; refresh noise on explicit PSI capture)
  runReconstruction(true, usePSI);

  document.getElementById('lbl-vis').textContent = state.showRays ? `V = ${m.visibility.toFixed(2)}` : 'RAYS OFF';
  document.getElementById('met-rings').textContent = state.showRays ? m.ringCount.toFixed(2) : '0.00';
  document.getElementById('met-icenter').textContent = state.showRays ? m.centerIntensity.toFixed(2) : '0.00';
  document.getElementById('met-rmse').textContent = state.showRays ? reconBuffers.rmse.toFixed(4) : '—';
  document.getElementById('lbl-phase-span').textContent = state.showRays ? `Δφ = ${reconBuffers.phaseSpanRad.toFixed(1)} rad` : 'Rays OFF';

  render2DFringeCanvas();
  render2DOpticalBench();
  render2DReconstructionCanvas();
  render1DProfileCanvas();
  updateCalculationSection(m);
}

function updateCalculationSection(m) {
  const setTxt = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  };
  const lambdaUm = state.lambdaNm * 0.001;
  setTxt('calc-in-lambda', `${state.lambdaNm.toFixed(1)} nm (${lambdaUm.toFixed(4)} μm)`);
  setTxt('calc-in-disp', `${state.dispUm.toFixed(3)} μm`);
  setTxt('calc-in-tx', `${state.tiltX.toFixed(2)} mrad`);
  setTxt('calc-in-ty', `${state.tiltY.toFixed(2)} mrad`);

  const statusPill = document.getElementById('calc-status-pill');
  if (!state.showRays) {
    if (statusPill) statusPill.textContent = 'Rays OFF (Outputs Paused)';
    setTxt('calc-out-tilt', `√(${state.tiltX.toFixed(2)}² + ${state.tiltY.toFixed(2)}²) = ${m.tiltMag.toFixed(3)} mrad (Rays OFF)`);
    setTxt('calc-out-opd', 'Rays OFF — turn Rays: ON to compute OPD output');
    setTxt('calc-out-phi', 'Rays OFF — I₀ = 0.000');
    setTxt('calc-out-rings', 'Rays OFF — 0.00 rings');
    setTxt('calc-out-vis', 'Rays OFF — no interference');
    setTxt('calc-out-psi', `${lambdaUm.toFixed(4)} / 8 = ${(lambdaUm / 8).toFixed(4)} μm per 90° step`);
    return;
  }

  if (statusPill) statusPill.textContent = `${m.status} • Live`;
  const opd0 = 2.0 * state.dispUm;
  const phi0 = (2.0 * Math.PI / lambdaUm) * opd0;
  const cosEdgeFactor = 1.0 - 1.0 / Math.sqrt(1.0 + TAN_THETA_MAX * TAN_THETA_MAX);
  const spotSep = m.tiltMag * SPOT_SHIFT_PER_MRAD;

  setTxt('calc-out-tilt', `√(${state.tiltX.toFixed(2)}² + ${state.tiltY.toFixed(2)}²) = ${m.tiltMag.toFixed(3)} mrad → ${m.status}`);
  setTxt('calc-out-opd', `2 × ${state.dispUm.toFixed(3)} = ${opd0.toFixed(3)} μm (m₀ = ${m.centerOrder.toFixed(2)} λ)`);
  setTxt('calc-out-phi', `φ₀ = ${phi0.toFixed(2)} rad → I₀ = ${m.centerIntensity.toFixed(3)}`);
  setTxt('calc-out-rings', `2 × ${Math.abs(state.dispUm).toFixed(3)} × ${cosEdgeFactor.toFixed(5)} / ${lambdaUm.toFixed(4)} = ${m.ringCount.toFixed(2)} rings`);
  setTxt('calc-out-vis', `|Δs| = ${spotSep.toFixed(3)} → V = ${m.visibility.toFixed(3)} (${(m.visibility * 100).toFixed(1)}%)`);
  setTxt('calc-out-psi', `${lambdaUm.toFixed(4)} / 8 = ${(lambdaUm / 8).toFixed(4)} μm per 90° step`);
}

// =========================================================================
// 6. USER ACTIONS, PSI ANIMATION & DATA LOGGING TABLE
// =========================================================================
function adjustParam(key, delta) {
  if (state.psiRunning && key === 'disp') return;
  if (key === 'tiltX') state.tiltX = Math.max(-3, Math.min(3, +(state.tiltX + delta).toFixed(2)));
  if (key === 'tiltY') state.tiltY = Math.max(-3, Math.min(3, +(state.tiltY + delta).toFixed(2)));
  if (key === 'disp')  state.dispUm = Math.max(-25, Math.min(25, +(state.dispUm + delta).toFixed(3)));
  syncAll(false);
}

const LAMBDA_PRESETS = [405, 488, 532, 589, 632.8];
function cycleWavelength() {
  const idx = LAMBDA_PRESETS.findIndex(v => Math.abs(v - state.lambdaNm) < 2);
  state.lambdaNm = LAMBDA_PRESETS[(idx + 1) % LAMBDA_PRESETS.length];
  syncAll(false);
}

function alignLab() {
  state.tiltX = 0; state.tiltY = 0;
  syncAll(false);
}

function misalignLab() {
  // Deterministic yet varied misalignment so user can practice zeroing tilts
  const s1 = (Math.random() > 0.5 ? 1 : -1) * (0.65 + Math.random() * 1.15);
  const s2 = (Math.random() > 0.5 ? 1 : -1) * (0.55 + Math.random() * 1.10);
  state.tiltX = +s1.toFixed(2);
  state.tiltY = +s2.toFixed(2);
  syncAll(false);
}

const rayNoticeEl = document.getElementById('ray-notice');
let rayNoticeTimer = null;

function showRayRequiredNotice(actionLabel = 'measure or log data') {
  const txt = document.getElementById('ray-notice-text');
  if (txt) {
    txt.textContent = `⚠ Laser Rays are OFF! Please turn Rays: ON first before trying to ${actionLabel}.`;
  }
  if (rayNoticeEl) {
    rayNoticeEl.classList.add('visible');
    clearTimeout(rayNoticeTimer);
    rayNoticeTimer = setTimeout(() => rayNoticeEl.classList.remove('visible'), 5000);
  }
  const logCalc = document.getElementById('log-calc');
  if (logCalc) {
    logCalc.innerHTML = '<span style="color:var(--warn);">⚠ Rays are OFF — turn <b>Rays: ON</b> first to measure data.</span>';
  }
}

function hideRayNotice() {
  if (rayNoticeEl) rayNoticeEl.classList.remove('visible');
  clearTimeout(rayNoticeTimer);
}

function triggerPSICapture() {
  if (!state.showRays) {
    showRayRequiredNotice('run 4-Step PSI reconstruction');
    return;
  }
  if (state.psiRunning) return;
  state.psiRunning = true;
  const psiBtn = document.getElementById('btn-run-psi');
  if (psiBtn) { psiBtn.disabled = true; psiBtn.textContent = 'Capturing PSI...'; }
  const lbl = document.getElementById('lbl-psi-state');
  const baseDisp = state.dispUm;
  const stepUm = (state.lambdaNm * 0.001) / 8.0; // lambda/8 per pi/2 step
  let step = 0;

  const advance = () => {
    if (step < 4) {
      lbl.textContent = `PSI ${step + 1}/4 (δ=${step * 90}°)`;
      state.dispUm = +(baseDisp + step * stepUm).toFixed(3);
      syncAll(false);
      step++;
      setTimeout(advance, 240);
    } else {
      state.dispUm = baseDisp;
      state.reconMode = 'reconstructed';
      document.querySelectorAll('.tab-btn').forEach(b => {
        b.classList.toggle('active', b.dataset.recon === 'reconstructed');
      });
      document.getElementById('lbl-recon-mode').textContent = 'PSI Recon Fringe';
      lbl.textContent = '4-Step PSI Done';
      state.psiRunning = false;
      if (psiBtn) { psiBtn.disabled = false; psiBtn.textContent = 'Run 4-Step PSI'; }
      syncAll(true);
    }
  };
  advance();
}

function logCurrentMeasurement() {
  if (!state.showRays) {
    showRayRequiredNotice('measure and log data');
    return;
  }
  hideRayNotice();
  const m = getLabMetrics();
  const row = {
    index: state.logs.length + 1,
    lambdaNm: state.lambdaNm,
    dispUm: state.dispUm,
    tiltX: state.tiltX,
    tiltY: state.tiltY,
    iCenter: m.centerIntensity,
    visibility: m.visibility,
    rings: m.ringCount,
    maxOpdWaves: reconBuffers.maxOpdWaves,
    rmse: reconBuffers.rmse,
    status: m.status
  };
  state.logs.push(row);
  renderLogTable();
}

function renderLogTable() {
  const tbody = document.getElementById('log-tbody');
  document.getElementById('log-count-pill').textContent = `${state.logs.length} row${state.logs.length === 1 ? '' : 's'}`;

  if (state.logs.length === 0) {
    tbody.innerHTML = `<tr><td colspan="11" style="text-align:center; color:var(--muted); padding:14px;">
      No measurements logged yet. Adjust Tilt X/Y, Displacement Δd, or Wavelength λ and click <b>+ Log Measurement</b>.
    </td></tr>`;
    document.getElementById('log-calc').innerHTML = 'Log ≥ 2 aligned points at different Δd to compute λ<sub>est</sub> = 2·Δ(Δd) / ΔN<sub>center</sub>.';
    return;
  }

  tbody.innerHTML = state.logs.map(r => {
    const cls = r.status === 'ALIGNED' ? 'badge-ok' : (r.status === 'NEAR ALIGN' ? 'badge-warn' : 'badge-bad');
    return `<tr>
      <td>#${r.index}</td>
      <td>${r.lambdaNm.toFixed(1)}</td>
      <td>${r.dispUm.toFixed(3)}</td>
      <td>${r.tiltX.toFixed(2)}</td>
      <td>${r.tiltY.toFixed(2)}</td>
      <td>${r.iCenter.toFixed(3)}</td>
      <td>${(r.visibility * 100).toFixed(1)}%</td>
      <td>${r.rings.toFixed(2)}</td>
      <td>${r.maxOpdWaves.toFixed(2)}</td>
      <td>${r.rmse.toFixed(4)}</td>
      <td class="${cls}">${r.status}</td>
    </tr>`;
  }).join('');

  // Auto-scroll to newest row
  const logBody = document.querySelector('.log-body');
  logBody.scrollTop = logBody.scrollHeight;

  // Derived wavelength calculation from aligned rows at the same wavelength with different Δd
  const aligned = state.logs.filter(r => r.status === 'ALIGNED');
  let foundPair = null;
  for (let i = aligned.length - 1; i >= 1 && !foundPair; i--) {
    for (let j = 0; j < i; j++) {
      const a = aligned[j], b = aligned[i];
      if (Math.abs(b.lambdaNm - a.lambdaNm) < 0.1 && Math.abs(b.dispUm - a.dispUm) > 0.05) {
        foundPair = [a, b];
        break;
      }
    }
  }
  if (foundPair) {
    const [a, b] = foundPair;
    const deltaD = Math.abs(b.dispUm - a.dispUm);
    const dN = Math.abs((2 * b.dispUm) / (b.lambdaNm * 0.001) - (2 * a.dispUm) / (a.lambdaNm * 0.001));
    if (dN > 1e-4) {
      const estNm = ((2 * deltaD) / dN) * 1000;
      document.getElementById('log-calc').innerHTML =
        `Aligned span: Δ(Δd) = <b>${deltaD.toFixed(3)} μm</b>, ΔN<sub>center</sub> = <b>${dN.toFixed(2)} fringes</b> → λ<sub>est</sub> = <b>${estNm.toFixed(1)} nm</b>`;
    }
  } else {
    document.getElementById('log-calc').innerHTML =
      'Log ≥ 2 aligned points at the same λ and different Δd to compute λ<sub>est</sub> = 2·Δ(Δd) / ΔN<sub>center</sub>.';
  }
}

function printExperimentReport() {
  const metaEl = document.getElementById('print-meta');
  if (metaEl) {
    const nowStr = new Date().toLocaleString();
    const rowText = `${state.logs.length} measurement${state.logs.length === 1 ? '' : 's'} logged`;
    metaEl.textContent = `Generated: ${nowStr} | λ = ${state.lambdaNm.toFixed(1)} nm | Δd = ${state.dispUm.toFixed(3)} μm | Tilt = (${state.tiltX.toFixed(2)}, ${state.tiltY.toFixed(2)}) mrad | ${rowText}`;
  }
  const drawer = document.getElementById('log-drawer');
  if (drawer && drawer.classList.contains('collapsed')) {
    drawer.classList.remove('collapsed');
    const collapseBtn = document.getElementById('btn-collapse-log');
    if (collapseBtn) collapseBtn.textContent = 'Collapse';
  }
  window.print();
}

// =========================================================================
// 7. DOM EVENT LISTENERS
// =========================================================================
let syncRafId = 0;
function scheduleSync() {
  if (syncRafId) return;
  syncRafId = requestAnimationFrame(() => {
    syncRafId = 0;
    syncAll(false);
  });
}

document.getElementById('slider-tilt-x').addEventListener('input', e => {
  const v = parseFloat(e.target.value);
  state.tiltX = Math.abs(v) <= 0.03 ? 0 : v;
  scheduleSync();
});
document.getElementById('slider-tilt-y').addEventListener('input', e => {
  const v = parseFloat(e.target.value);
  state.tiltY = Math.abs(v) <= 0.03 ? 0 : v;
  scheduleSync();
});
document.getElementById('btn-zero-tx').addEventListener('click', () => { state.tiltX = 0; syncAll(false); });
document.getElementById('btn-zero-ty').addEventListener('click', () => { state.tiltY = 0; syncAll(false); });
document.getElementById('slider-disp').addEventListener('input', e => {
  if (state.psiRunning) return;
  state.dispUm = parseFloat(e.target.value);
  scheduleSync();
});
document.getElementById('slider-lambda').addEventListener('input', e => {
  state.lambdaNm = parseFloat(e.target.value);
  scheduleSync();
});

document.querySelectorAll('[data-nudge]').forEach(btn => {
  btn.addEventListener('click', () => adjustParam(btn.dataset.nudge, parseFloat(btn.dataset.delta)));
});

document.querySelectorAll('[data-lambda]').forEach(btn => {
  btn.addEventListener('click', () => { state.lambdaNm = parseFloat(btn.dataset.lambda); syncAll(false); });
});

document.querySelectorAll('[data-recon]').forEach(btn => {
  btn.addEventListener('click', () => {
    state.reconMode = btn.dataset.recon;
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const map = { unwrapped: 'Unwrapped OPD', wrapped: 'Wrapped Phase', reconstructed: 'Recon Fringe' };
    document.getElementById('lbl-recon-mode').textContent = map[state.reconMode];
    render2DReconstructionCanvas();
  });
});

document.getElementById('btn-zpd').addEventListener('click', () => {
  if (state.psiRunning) return;
  state.dispUm = 0;
  syncAll(false);
});
document.getElementById('btn-half-wave').addEventListener('click', () => {
  adjustParam('disp', (state.lambdaNm * 0.001) / 4.0);
});
document.getElementById('btn-auto-scan').addEventListener('click', e => {
  state.autoScan = !state.autoScan;
  e.target.textContent = state.autoScan ? '❚❚ Scanning' : '▶ Auto-Scan';
  e.target.classList.toggle('active', state.autoScan);
  if (state.autoScan) startAutoScanLoop();
});

function syncRaysButtonUI() {
  const toggleBtn = document.getElementById('btn-toggle-rays');
  if (toggleBtn) {
    toggleBtn.textContent = state.showRays ? 'Laser Beam: ON' : 'Laser Beam: OFF';
    toggleBtn.classList.toggle('primary', state.showRays);
    toggleBtn.classList.toggle('warn', !state.showRays);
  }
}

document.getElementById('btn-align-zero').addEventListener('click', alignLab);
document.getElementById('btn-misalign').addEventListener('click', misalignLab);
document.getElementById('btn-toggle-rays').addEventListener('click', () => {
  state.showRays = !state.showRays;
  syncRaysButtonUI();
  if (state.showRays) {
    hideRayNotice();
    renderLogTable();
  }
  syncAll(false);
});

const btnNoticeRaysOn = document.getElementById('btn-notice-rays-on');
if (btnNoticeRaysOn) {
  btnNoticeRaysOn.addEventListener('click', () => {
    state.showRays = true;
    syncRaysButtonUI();
    hideRayNotice();
    renderLogTable();
    syncAll(false);
  });
}

syncRaysButtonUI();

const btnNoticeDismiss = document.getElementById('btn-notice-dismiss');
if (btnNoticeDismiss) btnNoticeDismiss.addEventListener('click', hideRayNotice);

document.getElementById('btn-run-psi').addEventListener('click', triggerPSICapture);
document.getElementById('btn-log-left').addEventListener('click', logCurrentMeasurement);
document.getElementById('btn-log-row').addEventListener('click', logCurrentMeasurement);
const btnPrintLog = document.getElementById('btn-print-log');
if (btnPrintLog) btnPrintLog.addEventListener('click', printExperimentReport);
document.getElementById('btn-clear-log').addEventListener('click', () => { state.logs = []; renderLogTable(); });

document.getElementById('btn-collapse-log').addEventListener('click', e => {
  const drawer = document.getElementById('log-drawer');
  drawer.classList.toggle('collapsed');
  e.target.textContent = drawer.classList.contains('collapsed') ? 'Expand' : 'Collapse';
});

const scrollToControls = () => {
  const sec = document.getElementById('controls-section');
  if (sec) sec.scrollIntoView({ behavior: 'smooth', block: 'start' });
};

const btnToggleHud = document.getElementById('btn-toggle-hud');
if (btnToggleHud) btnToggleHud.addEventListener('click', scrollToControls);

const btnZoomIn = document.getElementById('btn-zoom-in');
if (btnZoomIn) {
  btnZoomIn.addEventListener('click', () => {
    view2D.zoom = Math.min(2.8, +(view2D.zoom + 0.15).toFixed(2));
    sync2DBenchInteractionMode();
    render2DOpticalBench();
  });
}

const btnZoomOut = document.getElementById('btn-zoom-out');
if (btnZoomOut) {
  btnZoomOut.addEventListener('click', () => {
    view2D.zoom = Math.max(0.85, +(view2D.zoom - 0.15).toFixed(2));
    sync2DBenchInteractionMode();
    render2DOpticalBench();
  });
}

document.getElementById('btn-reset-cam').addEventListener('click', () => {
  view2D.zoom = 1.0;
  sync2DBenchInteractionMode();
  render2DOpticalBench();
});

window.addEventListener('keydown', e => {
  const tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : '';
  const isFormField = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'BUTTON' || (e.target && e.target.isContentEditable);
  if (e.code === 'Space' && document.body.classList.contains('in-simulation') && !isFormField) {
    e.preventDefault();
    logCurrentMeasurement();
  }
});

function resizeViewport() {
  if (!benchContainer || !benchCanvas) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, benchContainer.clientWidth || window.innerWidth);
  const h = Math.max(1, benchContainer.clientHeight || 460);
  benchCanvas.width = Math.round(w * dpr);
  benchCanvas.height = Math.round(h * dpr);
  render2DOpticalBench();
}

window.addEventListener('resize', resizeViewport);
if (typeof ResizeObserver !== 'undefined' && benchContainer) {
  new ResizeObserver(resizeViewport).observe(benchContainer);
}

// =========================================================================
// 8. LIGHTWEIGHT 2D AUTO-SCAN ANIMATION LOOP
// =========================================================================
let lastTime = performance.now();
let scanDir = 1;
let autoScanRafId = 0;

function startAutoScanLoop() {
  if (autoScanRafId) return;
  lastTime = performance.now();
  const tick = (now) => {
    const dt = Math.min(0.05, (now - lastTime) / 1000);
    lastTime = now;
    if (!state.autoScan) {
      autoScanRafId = 0;
      return;
    }
    if (document.body.classList.contains('in-simulation') && !state.psiRunning) {
      state.dispUm += scanDir * dt * 1.35;
      if (state.dispUm >= 24.0) { state.dispUm = 24.0; scanDir = -1; }
      if (state.dispUm <= -24.0) { state.dispUm = -24.0; scanDir = 1; }
      state.dispUm = +state.dispUm.toFixed(3);
      syncAll(false);
    }
    autoScanRafId = requestAnimationFrame(tick);
  };
  autoScanRafId = requestAnimationFrame(tick);
}

resizeViewport();
syncAll(false);
window.__labBooted = true;
// =========================================================================
// 9. LEFT HAMBURGER MENU, SECTION NAVIGATION, QUIZZES & FEEDBACK
// =========================================================================
const SECTION_LABELS = {
  aim: 'Aim',
  theory: 'Theory',
  pretest: 'Pretest',
  procedure: 'Procedure',
  simulation: 'Simulation',
  posttest: 'Posttest',
  reference: 'Reference',
  feedback: 'Feedback'
};

const navDrawer = document.getElementById('nav-drawer');
const navBackdrop = document.getElementById('nav-backdrop');

function openNavMenu() {
  if (navDrawer) navDrawer.classList.add('open');
  if (navBackdrop) navBackdrop.classList.add('open');
}

function closeNavMenu() {
  if (navDrawer) navDrawer.classList.remove('open');
  if (navBackdrop) navBackdrop.classList.remove('open');
}

function switchSection(name) {
  if (!SECTION_LABELS[name]) return;
  document.querySelectorAll('.lab-section').forEach(sec => {
    sec.classList.toggle('active', sec.dataset.section === name);
  });
  document.querySelectorAll('.nav-item').forEach(item => {
    item.classList.toggle('active', item.dataset.nav === name);
  });
  document.body.classList.toggle('in-simulation', name === 'simulation');
  closeNavMenu();
  window.scrollTo({ top: 0, behavior: 'instant' });
  if (name === 'simulation') {
    requestAnimationFrame(resizeViewport);
  }
}

document.body.classList.remove('in-simulation');

const btnMenu = document.getElementById('btn-menu');
const btnMenuClose = document.getElementById('btn-menu-close');
if (btnMenu) {
  btnMenu.addEventListener('click', () => {
    if (window.innerWidth <= 900) {
      if (navDrawer && navDrawer.classList.contains('open')) closeNavMenu();
      else openNavMenu();
    } else {
      document.body.classList.toggle('sidebar-collapsed');
      setTimeout(resizeViewport, 220);
    }
  });
}
if (btnMenuClose) btnMenuClose.addEventListener('click', closeNavMenu);
if (navBackdrop) navBackdrop.addEventListener('click', closeNavMenu);

window.addEventListener('keydown', e => {
  if (e.key === 'Escape') closeNavMenu();
});

document.querySelectorAll('[data-nav]').forEach(btn => {
  btn.addEventListener('click', () => switchSection(btn.dataset.nav));
});

document.querySelectorAll('[data-go]').forEach(btn => {
  btn.addEventListener('click', e => {
    if (btn.tagName === 'A') e.preventDefault();
    switchSection(btn.dataset.go);
  });
});

// Interactive Quizzes (Pretest & Posttest — 10 Questions Each)
const PRETEST_QUESTIONS = [
  {
    q: '1. A Michelson Interferometer forms interference fringes based on which optical principle?',
    opts: [
      'Division of wavefront (double slit)',
      'Division of amplitude using a semi-silvered beam splitter',
      'Polarization rotation in a calcite crystal',
      'Total internal reflection in an optical fiber'
    ],
    ans: 1,
    exp: 'A 50:50 beam splitter divides the incident wave amplitude into two orthogonal arms before recombining them.'
  },
  {
    q: '2. Why is a Compensator Plate placed in one arm of a Michelson Interferometer?',
    opts: [
      'To amplify the laser power',
      'To rotate the polarization by 90°',
      'To equalize the glass optical path length in both arms',
      'To convert circular fringes into straight lines'
    ],
    ans: 2,
    exp: 'The transmitted beam passes through the beam splitter glass substrate differently from the reflected beam; the parallel compensator plate equalizes glass dispersion.'
  },
  {
    q: '3. At what angle is the beam splitter typically oriented relative to the incoming laser beam?',
    opts: ['15°', '30°', '45°', '90°'],
    ans: 2,
    exp: 'A 45° orientation splits the beam into two perpendicular arms (0° and 90°) and directs returning beams onto the detector.'
  },
  {
    q: '4. When the two mirrors are aligned strictly perpendicular (zero tilt) with non-zero path difference d, what fringe shape appears?',
    opts: [
      'Concentric circular Haidinger fringes',
      'Equally spaced vertical stripes only',
      'Random speckle with zero contrast',
      'A single point dot with no rings'
    ],
    ans: 0,
    exp: 'With parallel virtual mirror planes, the OPD 2d cos θ depends only on radial inclination θ, producing circular Haidinger rings.'
  },
  {
    q: '5. If movable mirror M₁ is displaced by Δd = λ / 2, how much does the optical path difference (OPD) change?',
    opts: [
      'λ / 4 (quarter fringe)',
      'λ / 2 (half a fringe)',
      'λ (one full fringe cycle)',
      '2λ (two full fringe cycles)'
    ],
    ans: 2,
    exp: 'Because light travels to M₁ and back, ΔOPD = 2·Δd = 2·(λ/2) = λ, shifting the interference pattern by 1 full fringe.'
  },
  {
    q: '6. What is the condition for constructive interference (bright ring) in aligned Haidinger fringes?',
    opts: [
      '2d cos θ = mλ',
      '2d cos θ = (m + 1/2)λ',
      'd sin θ = mλ',
      '2d tan θ = (m + 1/4)λ'
    ],
    ans: 0,
    exp: 'Bright fringes appear whenever the round-trip optical path difference 2d cos θ equals an integer multiple of wavelength mλ.'
  },
  {
    q: '7. What kind of fringes are formed when the two mirrors are slightly tilted to form a thin air wedge near zero path difference?',
    opts: [
      'Concentric circular Haidinger fringes',
      'Localized straight/curved Fizeau fringes',
      'Diffraction Airy rings',
      'Chromatic dispersion rainbows'
    ],
    ans: 1,
    exp: 'A small angular tilt creates a linear thickness wedge, producing localized Fizeau fringes.'
  },
  {
    q: '8. What happens to the interference pattern at Zero Path Difference (Δd = 0) when the mirrors are perfectly aligned?',
    opts: [
      'Hundreds of tightly packed rings appear',
      'OPD is zero everywhere, producing a uniform broad central fringe',
      'The laser beam disappears',
      'Fringes turn into vertical stripes'
    ],
    ans: 1,
    exp: 'At Δd = 0 with zero tilt, 2d cos θ = 0 across the field, yielding a single uniform broad fringe.'
  },
  {
    q: '9. Fringe visibility V is defined in terms of maximum (I<sub>max</sub>) and minimum (I<sub>min</sub>) intensities as:',
    opts: [
      'V = (I<sub>max</sub> + I<sub>min</sub>) / (I<sub>max</sub> − I<sub>min</sub>)',
      'V = (I<sub>max</sub> − I<sub>min</sub>) / (I<sub>max</sub> + I<sub>min</sub>)',
      'V = I<sub>max</sub> · I<sub>min</sub>',
      'V = I<sub>min</sub> / I<sub>max</sub>'
    ],
    ans: 1,
    exp: 'Michelson visibility V = (I<sub>max</sub> − I<sub>min</sub>) / (I<sub>max</sub> + I<sub>min</sub>) ranges from 0 (no contrast) to 1 (maximum contrast).'
  },
  {
    q: '10. How many phase-shifted interferograms are captured in standard 4-Step Phase-Shifting Interferometry (PSI)?',
    opts: [
      '2 frames separated by π',
      '3 frames separated by π/3',
      '4 frames separated by π/2 (0, π/2, π, 3π/2)',
      '8 frames separated by 2π'
    ],
    ans: 2,
    exp: 'Standard 4-bucket PSI captures 4 frames at 0°, 90°, 180°, and 270° phase steps (λ/8 mirror increments).'
  }
];

const POSTTEST_QUESTIONS = [
  {
    q: '1. In the simulation, tilting Mirror M₂ (Tilt X ≠ 0 or Tilt Y ≠ 0) causes which observed change?',
    opts: [
      'Fringe rings stay centered and increase in contrast',
      'The circular bullseye shifts off-center into curved/tilt fringes and fringe visibility V decreases',
      'The laser wavelength shifts toward blue',
      'Zero Path Difference becomes infinite'
    ],
    ans: 1,
    exp: 'Mirror tilt adds a linear wedge phase term and separates the two Gaussian beam spots on the detector, lowering visibility.'
  },
  {
    q: '2. For λ = 632.8 nm, moving M₁ by +λ/4 (≈ 0.158 μm) produces what change at the center of the fringe pattern?',
    opts: [
      'No change in central intensity',
      'A π phase shift (bright center switches to dark, or dark to bright)',
      '10 new rings appear at the center',
      'The pattern rotates by 45°'
    ],
    ans: 1,
    exp: 'Δd = λ/4 changes OPD by 2·(λ/4) = λ/2, corresponding to a π radian phase shift (half a fringe).'
  },
  {
    q: '3. Suppose 20 central fringe shifts (ΔN = 20) are counted while translating M₁ by Δ(Δd) = 5.32 μm. What is the estimated wavelength λ?',
    opts: ['266.0 nm', '405.0 nm', '532.0 nm', '632.8 nm'],
    ans: 2,
    exp: 'Using λ = 2·Δ(Δd) / ΔN = (2 × 5.32 μm) / 20 = 0.532 μm = 532.0 nm.'
  },
  {
    q: '4. If M₁ is translated by 3.164 μm using a 632.8 nm He-Ne laser, how many fringes shift past the center?',
    opts: ['5 fringes', '10 fringes', '15 fringes', '20 fringes'],
    ans: 1,
    exp: 'ΔN = 2·Δd / λ = (2 × 3.164 μm) / 0.6328 μm = 10 fringes.'
  },
  {
    q: '5. What is the physical step size Δd per frame in 4-Step PSI to achieve a π/2 (90°) phase step?',
    opts: ['λ / 2', 'λ / 4', 'λ / 8', 'λ / 16'],
    ans: 2,
    exp: 'Since Δφ = (2π/λ)·(2·Δd), setting Δφ = π/2 gives Δd = λ / 8 per step.'
  },
  {
    q: '6. In the 4-Step PSI algorithm, wrapped phase φ<sub>w</sub>(x, y) is calculated using:',
    opts: [
      'atan2(I₃ − I₁, I₀ − I₂)',
      'atan2(I₀ + I₂, I₁ + I₃)',
      '(I₀ − I₁) / (I₂ + I₃)',
      'cos⁻¹(I₀ − I₃)'
    ],
    ans: 0,
    exp: 'The 4-bucket arctangent formula φ<sub>w</sub> = atan2(I₃ − I₁, I₀ − I₂) cancels background DC bias and modulation amplitude.'
  },
  {
    q: '7. Why is 2D phase unwrapping required after computing φ<sub>w</sub> = atan2(I₃ − I₁, I₀ − I₂)?',
    opts: [
      'Because atan2 wraps phase into [−π, π] with 2π jump discontinuities',
      'Because the laser changes frequency during the scan',
      'To remove the compensator plate from the image',
      'To convert RGB color into grayscale'
    ],
    ans: 0,
    exp: 'The arctangent function only returns principal values in [−π, π]; unwrapping restores the continuous OPD surface.'
  },
  {
    q: '8. When switching from a 632.8 nm (red) laser to a 405 nm (violet) laser at the same fixed displacement Δd, the number of circular rings on the screen:',
    opts: [
      'Decreases because violet has shorter wavelength',
      'Increases because more wavelengths fit into the same OPD',
      'Remains identical',
      'Drops to zero'
    ],
    ans: 1,
    exp: 'Since N ∝ ΔOPD / λ, a shorter wavelength λ (405 nm) produces higher ring density for the same Δd.'
  },
  {
    q: '9. In the simulation, why is data logging blocked when "Rays: OFF" is selected?',
    opts: [
      'Because the micrometer stage locks automatically',
      'Because no laser light reaches the detector, so valid interference data cannot be measured',
      'Because CSV export only works for green light',
      'Because the page refreshes automatically'
    ],
    ans: 1,
    exp: 'Without active laser rays reaching the screen, no physical interference signal exists to measure or reconstruct.'
  },
  {
    q: '10. Under what condition does the simulation report ALIGNED status with centered Haidinger rings?',
    opts: [
      'Only when Δd = 0 μm',
      'When total mirror tilt √(TiltX² + TiltY²) ≤ 0.20 mrad',
      'When Tilt X = 3.00 mrad and Tilt Y = 0.00 mrad',
      'Only when wavelength is 632.8 nm'
    ],
    ans: 1,
    exp: 'Alignment depends on mirror parallelism (Tilt X and Tilt Y near zero: √(TiltX² + TiltY²) ≤ 0.20 mrad), regardless of Δd.'
  }
];

function setupQuiz(prefix, questions) {
  const containerEl = document.getElementById(`${prefix}-container`);
  const scoreEl = document.getElementById(`${prefix}-score`);
  const submitBtn = document.getElementById(`btn-submit-${prefix}`);
  const resetBtn = document.getElementById(`btn-reset-${prefix}`);
  if (!containerEl) return;
  let isSubmitted = false;

  function render() {
    isSubmitted = false;
    containerEl.classList.remove('quiz-locked');
    containerEl.innerHTML = questions.map((item, qi) => `
      <div class="quiz-card" data-q="${qi}">
        <div class="quiz-q">${item.q}</div>
        <div class="quiz-opts">
          ${item.opts.map((opt, oi) => `
            <label class="quiz-opt">
              <input type="radio" name="${prefix}-q${qi}" value="${oi}" />
              <span>${opt}</span>
            </label>
          `).join('')}
        </div>
        <div class="quiz-exp" id="${prefix}-exp-${qi}"></div>
      </div>
    `).join('');
    if (scoreEl) scoreEl.textContent = 'Score: Not graded';
    if (submitBtn) {
      submitBtn.disabled = false;
      submitBtn.textContent = prefix === 'pretest' ? 'Check Pretest Answers' : 'Check Posttest Answers';
    }
  }

  render();

  if (submitBtn) {
    submitBtn.addEventListener('click', () => {
      if (isSubmitted) return;
      isSubmitted = true;
      let correct = 0;
      questions.forEach((item, qi) => {
        const chosen = containerEl.querySelector(`input[name="${prefix}-q${qi}"]:checked`);
        const expEl = document.getElementById(`${prefix}-exp-${qi}`);
        if (!expEl) return;
        if (chosen && parseInt(chosen.value, 10) === item.ans) {
          correct++;
          expEl.className = 'quiz-exp ok';
          expEl.innerHTML = `✓ Correct! ${item.exp}`;
        } else {
          expEl.className = 'quiz-exp bad';
          expEl.innerHTML = `✕ Correct answer: "${item.opts[item.ans]}". ${item.exp}`;
        }
      });
      // Lock all radio options until Reset Quiz is clicked
      containerEl.querySelectorAll('input[type="radio"]').forEach(inp => {
        inp.disabled = true;
      });
      containerEl.classList.add('quiz-locked');
      submitBtn.disabled = true;
      submitBtn.textContent = 'Submitted (Click Reset to Edit)';
      if (scoreEl) scoreEl.textContent = `Score: ${correct} / ${questions.length}`;
    });
  }

  if (resetBtn) {
    resetBtn.addEventListener('click', render);
  }
}

setupQuiz('pretest', PRETEST_QUESTIONS);
setupQuiz('posttest', POSTTEST_QUESTIONS);

// Feedback Form Persistence
const FB_STORAGE_KEY = 'michelson_vr_lab_feedback_v1';
const fbForm = document.getElementById('feedback-form');
const fbHistory = document.getElementById('fb-history');
const fbStatus = document.getElementById('fb-status');
const btnClearFb = document.getElementById('btn-clear-fb');

function loadFeedbackEntries() {
  try {
    return JSON.parse(localStorage.getItem(FB_STORAGE_KEY) || '[]');
  } catch {
    return [];
  }
}

function renderFeedbackHistory() {
  if (!fbHistory) return;
  const items = loadFeedbackEntries();
  if (items.length === 0) {
    fbHistory.innerHTML = '';
    return;
  }
  fbHistory.innerHTML = `<div style="font-size:12px;font-weight:700;color:var(--accent);margin-top:4px;">Submitted Feedback (${items.length})</div>` +
    items.slice().reverse().map(it => {
      const safeName = (it.name || 'Anonymous').replace(/</g, '&lt;');
      const safeNotes = (it.comments || 'No additional comments.').replace(/</g, '&lt;');
      const feats = (it.features || []).join(', ') || 'General';
      return `<div class="fb-entry">
        <div style="display:flex;justify-content:space-between;gap:8px;margin-bottom:4px;">
          <strong>${safeName}</strong>
          <span style="color:var(--warn);">Rating: ${it.rating}/5</span>
        </div>
        <div style="font-size:11.5px;color:var(--muted);margin-bottom:4px;">Helpful: ${feats} • ${it.time}</div>
        <div>${safeNotes}</div>
      </div>`;
    }).join('');
}

if (fbForm) {
  renderFeedbackHistory();
  fbForm.addEventListener('submit', e => {
    e.preventDefault();
    const name = document.getElementById('fb-name').value.trim();
    const rating = document.getElementById('fb-rating').value;
    const comments = document.getElementById('fb-comments').value.trim();
    const features = Array.from(document.querySelectorAll('input[name="fb-feat"]:checked')).map(cb => cb.value);

    const list = loadFeedbackEntries();
    list.push({ name, rating, comments, features, time: new Date().toLocaleString() });
    try {
      localStorage.setItem(FB_STORAGE_KEY, JSON.stringify(list));
    } catch {}
    fbForm.reset();
    if (fbStatus) fbStatus.textContent = '✓ Feedback saved locally!';
    renderFeedbackHistory();
  });
}

if (btnClearFb) {
  btnClearFb.addEventListener('click', () => {
    try { localStorage.removeItem(FB_STORAGE_KEY); } catch {}
    if (fbStatus) fbStatus.textContent = 'Saved feedback cleared.';
    renderFeedbackHistory();
  });
}

// =========================================================================
// 10. LIGHT THEME CONFIGURATION
// =========================================================================
document.documentElement.classList.add('theme-light');
document.body.classList.add('theme-light');

// =========================================================================
// 11. RATE ME & REPORT A BUG MODALS
// =========================================================================
const modalRate = document.getElementById('modal-rate');
const modalBug = document.getElementById('modal-bug');
const btnRateMe = document.getElementById('btn-rate-me');
const btnReportBug = document.getElementById('btn-report-bug');
const headerStars = document.getElementById('header-stars');
let selectedRating = 4;

function openModal(el) {
  if (el) el.classList.add('open');
}

function closeModal(el) {
  if (el) el.classList.remove('open');
}

function updateHeaderStars(rating) {
  if (!headerStars) return;
  headerStars.title = `Experiment Rating: ${rating}.0 / 5`;
  headerStars.innerHTML = [1, 2, 3, 4, 5].map(n =>
    `<span class="star ${n <= rating ? 'filled' : 'half'}">${n <= rating ? '★' : '☆'}</span>`
  ).join('');
}

if (btnRateMe) {
  btnRateMe.addEventListener('click', () => {
    const st = document.getElementById('rate-status');
    if (st) st.textContent = '';
    openModal(modalRate);
  });
}

if (btnReportBug) {
  btnReportBug.addEventListener('click', () => {
    const st = document.getElementById('bug-status');
    if (st) st.textContent = '';
    openModal(modalBug);
  });
}

document.querySelectorAll('[data-close-modal]').forEach(btn => {
  btn.addEventListener('click', () => closeModal(document.getElementById(btn.dataset.closeModal)));
});

[modalRate, modalBug].forEach(m => {
  if (m) {
    m.addEventListener('click', e => {
      if (e.target === m) closeModal(m);
    });
  }
});

window.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    closeModal(modalRate);
    closeModal(modalBug);
  }
});

document.querySelectorAll('#rate-stars-picker .rate-star').forEach(starBtn => {
  starBtn.addEventListener('click', () => {
    selectedRating = parseInt(starBtn.dataset.rate, 10);
    document.querySelectorAll('#rate-stars-picker .rate-star').forEach(b => {
      b.classList.toggle('active', parseInt(b.dataset.rate, 10) <= selectedRating);
    });
  });
});

const btnSubmitRate = document.getElementById('btn-submit-rate');
if (btnSubmitRate) {
  btnSubmitRate.addEventListener('click', () => {
    updateHeaderStars(selectedRating);
    const noteEl = document.getElementById('rate-note');
    const note = noteEl ? noteEl.value.trim() : '';
    try {
      localStorage.setItem('michelson_vr_lab_rating_v1', JSON.stringify({ rating: selectedRating, note, time: new Date().toLocaleString() }));
    } catch {}
    if (noteEl) noteEl.value = '';
    const st = document.getElementById('rate-status');
    if (st) st.textContent = `✓ Thank you! Rated ${selectedRating}/5.`;
  });
}

const BUG_STORAGE_KEY = 'michelson_vr_lab_bugs_v1';
const bugForm = document.getElementById('bug-form');
const bugHistoryEl = document.getElementById('bug-history');
const bugCountLabel = document.getElementById('bug-count-label');
const btnExportBugs = document.getElementById('btn-export-bugs');
const btnClearBugs = document.getElementById('btn-clear-bugs');

function loadBugReports() {
  try {
    return JSON.parse(localStorage.getItem(BUG_STORAGE_KEY) || '[]');
  } catch {
    return [];
  }
}

function renderBugHistory() {
  if (!bugHistoryEl) return;
  const list = loadBugReports();
  if (bugCountLabel) bugCountLabel.textContent = `Reported Bugs (${list.length})`;
  if (list.length === 0) {
    bugHistoryEl.innerHTML = '<div style="font-size:12px;color:var(--muted);">No bugs reported yet.</div>';
    return;
  }
  bugHistoryEl.innerHTML = list.slice().reverse().map(b => {
    const safeSec = (b.section || 'General').replace(/</g, '&lt;');
    const safeDesc = (b.desc || '').replace(/</g, '&lt;');
    return `<div class="bug-entry">
      <div style="display:flex;justify-content:space-between;gap:8px;margin-bottom:3px;">
        <strong style="color:var(--accent);font-family:var(--font-mono);">${b.ticket}</strong>
        <span style="color:var(--muted);font-size:11px;">${safeSec} • ${b.time}</span>
      </div>
      <div>${safeDesc}</div>
    </div>`;
  }).join('');
}

if (bugForm) {
  renderBugHistory();
  bugForm.addEventListener('submit', e => {
    e.preventDefault();
    const section = document.getElementById('bug-section').value;
    const desc = document.getElementById('bug-desc').value.trim();
    if (!desc) return;
    const ticket = 'BUG-' + Math.floor(1000 + Math.random() * 9000);
    const prev = loadBugReports();
    prev.push({ ticket, section, desc, time: new Date().toLocaleString() });
    try {
      localStorage.setItem(BUG_STORAGE_KEY, JSON.stringify(prev));
    } catch {}
    bugForm.reset();
    const st = document.getElementById('bug-status');
    if (st) st.textContent = `✓ Bug report ${ticket} recorded!`;
    renderBugHistory();
  });
}

if (btnExportBugs) {
  btnExportBugs.addEventListener('click', () => {
    const list = loadBugReports();
    if (list.length === 0) return;
    const blob = new Blob([JSON.stringify(list, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'michelson_reported_bugs.json';
    a.click();
    URL.revokeObjectURL(url);
  });
}

if (btnClearBugs) {
  btnClearBugs.addEventListener('click', () => {
    try { localStorage.removeItem(BUG_STORAGE_KEY); } catch {}
    const st = document.getElementById('bug-status');
    if (st) st.textContent = 'Bug history cleared.';
    renderBugHistory();
  });
}
})();
