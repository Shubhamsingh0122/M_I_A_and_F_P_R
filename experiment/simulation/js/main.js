(() => {
  'use strict';
  if (typeof THREE === 'undefined') {
    const b = document.getElementById('boot-banner');
    if (b) b.style.display = 'grid';
    return;
  }

  function applySRGB(tex) {
    if (!tex) return;
    if ('colorSpace' in tex && THREE.SRGBColorSpace) {
      tex.colorSpace = THREE.SRGBColorSpace;
    } else if ('encoding' in tex && THREE.sRGBEncoding) {
      tex.encoding = THREE.sRGBEncoding;
    }
  }

// =========================================================================
// 1. LAB STATE & PHYSICS ENGINE
// =========================================================================
const state = {
  tiltX: 0.0,        // mrad [-3.0, 3.0]
  tiltY: 0.0,        // mrad [-3.0, 3.0]
  dispUm: 14.0,      // micrometers [-25.0, 25.0]
  lambdaNm: 632.8,   // nanometers [400, 700]
  autoScan: false,
  showRays: true,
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

function runReconstruction(useFourStepPSI = false, addNoise = false) {
  const N = GRID_N;
  const total = N * N;
  const { wrapped, unwrapped, reconIntensity, obsIntensity } = reconBuffers;
  const half = (N - 1) / 2;

  // Capture 4 phase-shifted frames (delta = 0, pi/2, pi, 3pi/2) -> physical shifts 0, lambda/8, lambda/4, 3lambda/8
  const dSteps = [0, Math.PI * 0.5, Math.PI, Math.PI * 1.5];

  for (let j = 0; j < N; j++) {
    const v = -((j / (N - 1)) * 2.0 - 1.0) * 0.88;
    for (let i = 0; i < N; i++) {
      const u = ((i / (N - 1)) * 2.0 - 1.0) * 0.88;
      const idx = j * N + i;

      if (useFourStepPSI) {
        const noise = () => (addNoise ? (Math.random() - 0.5) * 0.014 : 0);
        const I0 = computeOpticsAt(u, v, state.dispUm, dSteps[0]).intensity + noise();
        const I1 = computeOpticsAt(u, v, state.dispUm, dSteps[1]).intensity + noise();
        const I2 = computeOpticsAt(u, v, state.dispUm, dSteps[2]).intensity + noise();
        const I3 = computeOpticsAt(u, v, state.dispUm, dSteps[3]).intensity + noise();
        obsIntensity[idx] = Math.max(0, Math.min(1, I0));
        // Classic 4-bucket PSI arctan formula: atan2(I3 - I1, I0 - I2)
        wrapped[idx] = Math.atan2(I3 - I1, I0 - I2);
      } else {
        const res = computeOpticsAt(u, v, state.dispUm, 0);
        obsIntensity[idx] = res.intensity;
        wrapped[idx] = Math.atan2(Math.sin(res.phi), Math.cos(res.phi));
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
    const v = -((j / (N - 1)) * 2.0 - 1.0) * 0.88;
    for (let i = 0; i < N; i++) {
      const u = ((i / (N - 1)) * 2.0 - 1.0) * 0.88;
      const idx = j * N + i;
      const val = unwrapped[idx];
      if (val < minU) minU = val;
      if (val > maxU) maxU = val;

      const { e1, e2 } = computeOpticsAt(u, v);
      const rInt = 0.25 * (e1 * e1 + e2 * e2 + 2.0 * e1 * e2 * Math.cos(val));
      reconIntensity[idx] = rInt;

      if (u * u + v * v <= 0.72) {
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

// Turbo-like perceptual scientific colormap [0..1] -> [r,g,b 0..255]
function scientificColormap(t) {
  const x = Math.max(0, Math.min(1, t));
  const r = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 3))));
  const g = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 2))));
  const b = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 1))));
  return [r, g, b];
}

// =========================================================================
// 3. THREE.JS + WEBXR 3D OPTICAL LAB SCENE
// =========================================================================
const container = document.getElementById('webgl-container');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x070b14);
scene.fog = new THREE.FogExp2(0x070b14, 0.085);

const camera = new THREE.PerspectiveCamera(52, window.innerWidth / window.innerHeight, 0.05, 40);
// Camera Rig stays at origin on desktop (so OrbitControls works cleanly) and moves to standing position in VR
const cameraRig = new THREE.Group();
scene.add(cameraRig);
camera.position.set(0.55, 1.62, 0.92);
cameraRig.add(camera);

let renderer;
try {
  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
} catch (err) {
  container.innerHTML = `<div style="display:grid;place-items:center;height:100%;color:#f87171;font-family:sans-serif;padding:24px;text-align:center;">
    <div><h2>WebGL Initialization Failed</h2><p style="color:#94a3b8;margin-top:8px;">${err.message}</p></div>
  </div>`;
  throw err;
}
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.xr.enabled = true;
container.appendChild(renderer.domElement);

renderer.xr.addEventListener('sessionstart', () => {
  cameraRig.position.set(0, 0, 1.05);
});
renderer.xr.addEventListener('sessionend', () => {
  cameraRig.position.set(0, 0, 0);
  camera.position.set(0.55, 1.62, 0.92);
  controls.target.set(0, 1.05, -0.45);
  controls.update();
});

// Mount VRButton cleanly
const vrMount = document.getElementById('vr-btn-mount');
const VRButtonApi = THREE.VRButton || (typeof VRButton !== 'undefined' ? VRButton : null);
if (VRButtonApi) {
  const vrBtn = VRButtonApi.createButton(renderer);
  vrMount.appendChild(vrBtn);
}

const OrbitControlsCtor = THREE.OrbitControls || window.OrbitControls;
const controls = new OrbitControlsCtor(camera, renderer.domElement);
controls.target.set(0, 1.05, -0.45);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.minDistance = 0.45;
controls.maxDistance = 4.5;
controls.maxPolarAngle = Math.PI * 0.49;

// Lab Lighting
scene.add(new THREE.AmbientLight(0x94a3b8, 0.55));
const keyLight = new THREE.DirectionalLight(0xe0f2fe, 1.35);
keyLight.position.set(1.6, 3.2, 1.8);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
scene.add(keyLight);

const rimLight = new THREE.DirectionalLight(0x6366f1, 0.55);
rimLight.position.set(-2.2, 2.0, -1.5);
scene.add(rimLight);

const laserGlowLight = new THREE.PointLight(0xff3333, 0.6, 1.8);
laserGlowLight.position.set(0, 1.15, -0.45);
scene.add(laserGlowLight);

// Lab Room Floor & Grid
const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(18, 18),
  new THREE.MeshStandardMaterial({ color: 0x0b1120, roughness: 0.85, metalness: 0.1 })
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

const grid = new THREE.GridHelper(14, 28, 0x1e3a5f, 0x132038);
grid.position.y = 0.002;
scene.add(grid);

// -------------------------------------------------------------------------
// Optical Breadboard Table
// -------------------------------------------------------------------------
const benchGroup = new THREE.Group();
scene.add(benchGroup);

const TABLE_Y = 0.90;
const AXIS_Y = 1.08;
const BS_POS = new THREE.Vector3(0, AXIS_Y, -0.45);

// Procedural tapped hole breadboard texture
const bbCanvas = document.createElement('canvas');
bbCanvas.width = 512; bbCanvas.height = 512;
const bctx = bbCanvas.getContext('2d');
bctx.fillStyle = '#181e29';
bctx.fillRect(0, 0, 512, 512);
bctx.fillStyle = '#090c12';
for (let y = 16; y < 512; y += 32) {
  for (let x = 16; x < 512; x += 32) {
    bctx.beginPath();
    bctx.arc(x, y, 4.5, 0, Math.PI * 2);
    bctx.fill();
    bctx.strokeStyle = '#334155';
    bctx.lineWidth = 1;
    bctx.stroke();
  }
}
const bbTex = new THREE.CanvasTexture(bbCanvas);
bbTex.wrapS = bbTex.wrapT = THREE.RepeatWrapping;
bbTex.repeat.set(3, 2.5);

const tableTop = new THREE.Mesh(
  new THREE.BoxGeometry(1.65, 0.08, 1.35),
  new THREE.MeshStandardMaterial({ map: bbTex, roughness: 0.45, metalness: 0.72 })
);
tableTop.position.set(0, TABLE_Y - 0.04, -0.45);
tableTop.receiveShadow = true;
tableTop.castShadow = true;
benchGroup.add(tableTop);

// Table edge trim & vibration isolation legs
const legMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.8, roughness: 0.35 });
[[-0.72, -1.0], [0.72, -1.0], [-0.72, 0.1], [0.72, 0.1]].forEach(([lx, lz]) => {
  const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.055, TABLE_Y - 0.08, 16), legMat);
  leg.position.set(lx, (TABLE_Y - 0.08) / 2, lz);
  leg.castShadow = true;
  benchGroup.add(leg);
});

// Helper: create optical post + base
const anodizedDark = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.38, metalness: 0.75 });
const steelMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.25, metalness: 0.9 });
const brassMat = new THREE.MeshStandardMaterial({ color: 0xf59e0b, roughness: 0.3, metalness: 0.85 });

function addOpticalPost(parent, x, z, topY = AXIS_Y - 0.04) {
  const h = topY - TABLE_Y;
  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.044, 0.015, 24), anodizedDark);
  base.position.set(x, TABLE_Y + 0.0075, z);
  parent.add(base);
  const post = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, h, 16), steelMat);
  post.position.set(x, TABLE_Y + 0.015 + h / 2, z);
  post.castShadow = true;
  parent.add(post);
}

// -------------------------------------------------------------------------
// 1) Laser Source (-X arm)
// -------------------------------------------------------------------------
const LASER_X = -0.60;
addOpticalPost(benchGroup, LASER_X, BS_POS.z, AXIS_Y - 0.035);
const laserBody = new THREE.Mesh(
  new THREE.CylinderGeometry(0.036, 0.036, 0.22, 24),
  new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.35, metalness: 0.7 })
);
laserBody.rotation.z = Math.PI / 2;
laserBody.position.set(LASER_X, AXIS_Y, BS_POS.z);
laserBody.castShadow = true;
benchGroup.add(laserBody);

const laserAperture = new THREE.Mesh(
  new THREE.CylinderGeometry(0.014, 0.014, 0.025, 20),
  anodizedDark
);
laserAperture.rotation.z = Math.PI / 2;
laserAperture.position.set(LASER_X + 0.115, AXIS_Y, BS_POS.z);
benchGroup.add(laserAperture);

const laserEmitterGlow = new THREE.Mesh(
  new THREE.CircleGeometry(0.009, 20),
  new THREE.MeshBasicMaterial({ color: 0xff2222 })
);
laserEmitterGlow.rotation.y = Math.PI / 2;
laserEmitterGlow.position.set(LASER_X + 0.128, AXIS_Y, BS_POS.z);
benchGroup.add(laserEmitterGlow);

// -------------------------------------------------------------------------
// 2) Beam Splitter (BS) & Compensator Plate (at Origin BS_POS)
// -------------------------------------------------------------------------
addOpticalPost(benchGroup, BS_POS.x, BS_POS.z, AXIS_Y - 0.055);
const bsHolder = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.012, 0.11), anodizedDark);
bsHolder.position.set(BS_POS.x, AXIS_Y - 0.055, BS_POS.z);
bsHolder.rotation.y = -Math.PI / 4;
benchGroup.add(bsHolder);

const glassMat = new THREE.MeshPhysicalMaterial({
  color: 0xa5f3fc,
  transparent: true,
  opacity: 0.30,
  roughness: 0.08,
  metalness: 0.15,
  clearcoat: 1.0,
  reflectivity: 0.9,
  depthWrite: false,
  side: THREE.DoubleSide
});
const bsPlate = new THREE.Mesh(new THREE.BoxGeometry(0.095, 0.095, 0.008), glassMat);
bsPlate.position.copy(BS_POS);
bsPlate.rotation.y = -Math.PI / 4;
benchGroup.add(bsPlate);

// Compensator plate parallel to BS in arm 1
const compPlate = new THREE.Mesh(new THREE.BoxGeometry(0.085, 0.085, 0.007), glassMat);
compPlate.position.set(BS_POS.x + 0.085, AXIS_Y, BS_POS.z);
compPlate.rotation.y = -Math.PI / 4;
benchGroup.add(compPlate);

// -------------------------------------------------------------------------
// 3) Movable Mirror M1 (+X arm on Precision Micrometer Stage)
// -------------------------------------------------------------------------
const M1_BASE_X = 0.44;
const stageBase = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.032, 0.11), anodizedDark);
stageBase.position.set(M1_BASE_X, TABLE_Y + 0.016, BS_POS.z);
benchGroup.add(stageBase);

// Micrometer barrel along +X
const microBarrel = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.11, 20), steelMat);
microBarrel.rotation.z = Math.PI / 2;
microBarrel.position.set(M1_BASE_X + 0.16, TABLE_Y + 0.025, BS_POS.z);
benchGroup.add(microBarrel);

const microThimble = new THREE.Mesh(new THREE.CylinderGeometry(0.021, 0.021, 0.045, 24), brassMat);
microThimble.rotation.z = Math.PI / 2;
microThimble.position.set(M1_BASE_X + 0.21, TABLE_Y + 0.025, BS_POS.z);
benchGroup.add(microThimble);

const m1Carriage = new THREE.Group();
m1Carriage.position.set(M1_BASE_X, TABLE_Y + 0.032, BS_POS.z);
benchGroup.add(m1Carriage);

const m1Post = new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, AXIS_Y - (TABLE_Y + 0.032), 16), steelMat);
m1Post.position.y = (AXIS_Y - (TABLE_Y + 0.032)) / 2;
m1Carriage.add(m1Post);

const m1Mount = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.105, 0.105), anodizedDark);
m1Mount.position.y = AXIS_Y - (TABLE_Y + 0.032);
m1Carriage.add(m1Mount);

const mirrorSurfaceMat = new THREE.MeshStandardMaterial({
  color: 0xf1f5f9,
  metalness: 0.96,
  roughness: 0.04
});
const m1Glass = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.042, 0.008, 32), mirrorSurfaceMat);
m1Glass.rotation.z = Math.PI / 2;
m1Glass.position.set(-0.014, AXIS_Y - (TABLE_Y + 0.032), 0);
m1Carriage.add(m1Glass);

// -------------------------------------------------------------------------
// 4) Fixed Mirror M2 (-Z arm on Kinematic Tilt Mount)
// -------------------------------------------------------------------------
const M2_Z = -0.90;
addOpticalPost(benchGroup, BS_POS.x, M2_Z, AXIS_Y - 0.04);
const m2Backplate = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.11, 0.015), anodizedDark);
m2Backplate.position.set(BS_POS.x, AXIS_Y, M2_Z - 0.022);
benchGroup.add(m2Backplate);

// Kinematic adjustment screws (visual feedback)
const knobPitch = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 0.03, 16), brassMat);
knobPitch.rotation.x = Math.PI / 2;
knobPitch.position.set(BS_POS.x + 0.038, AXIS_Y + 0.038, M2_Z - 0.038);
benchGroup.add(knobPitch);

const knobYaw = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 0.03, 16), brassMat);
knobYaw.rotation.x = Math.PI / 2;
knobYaw.position.set(BS_POS.x - 0.038, AXIS_Y - 0.038, M2_Z - 0.038);
benchGroup.add(knobYaw);

const m2TiltGroup = new THREE.Group();
m2TiltGroup.position.set(BS_POS.x, AXIS_Y, M2_Z);
benchGroup.add(m2TiltGroup);

const m2Mount = new THREE.Mesh(new THREE.BoxGeometry(0.102, 0.102, 0.016), anodizedDark);
m2TiltGroup.add(m2Mount);
const m2Glass = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.042, 0.008, 32), mirrorSurfaceMat);
m2Glass.rotation.x = Math.PI / 2;
m2Glass.position.z = 0.011;
m2TiltGroup.add(m2Glass);

// -------------------------------------------------------------------------
// 5) Observation Screen (+Z arm) with Real-Time WebGL Shader
// -------------------------------------------------------------------------
const SCREEN_Z = 0.08;
addOpticalPost(benchGroup, BS_POS.x, SCREEN_Z, AXIS_Y - 0.10);

const screenFrame = new THREE.Mesh(new THREE.BoxGeometry(0.26, 0.26, 0.014), anodizedDark);
screenFrame.position.set(BS_POS.x, AXIS_Y, SCREEN_Z);
// Cutout frame look via rim + recessed glowing screen
benchGroup.add(screenFrame);

const fringeUniforms = {
  uColor: { value: new THREE.Color(1.0, 0.15, 0.1) },
  uDispUm: { value: state.dispUm },
  uLambdaUm: { value: state.lambdaNm * 0.001 },
  uTiltX: { value: state.tiltX },
  uTiltY: { value: state.tiltY },
  uTanMax: { value: TAN_THETA_MAX },
  uBeamW: { value: W_BEAM },
  uTiltWUm: { value: TILT_W_UM },
  uSpotShift: { value: SPOT_SHIFT_PER_MRAD }
};

const fringeShaderMat = new THREE.ShaderMaterial({
  uniforms: fringeUniforms,
  side: THREE.DoubleSide,
  vertexShader: `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: `
    precision highp float;
    varying vec2 vUv;
    uniform vec3 uColor;
    uniform float uDispUm;
    uniform float uLambdaUm;
    uniform float uTiltX;
    uniform float uTiltY;
    uniform float uTanMax;
    uniform float uBeamW;
    uniform float uTiltWUm;
    uniform float uSpotShift;

    void main() {
      vec2 p = vUv * 2.0 - 1.0;
      float r2 = dot(p, p);
      if (r2 > 0.98) {
        gl_FragColor = vec4(0.03, 0.04, 0.06, 1.0);
        return;
      }
      float cosTheta = 1.0 / sqrt(1.0 + r2 * uTanMax * uTanMax);
      float opdCirc = 2.0 * uDispUm * cosTheta;
      float opdTilt = 2.0 * (uTiltX * 1e-3 * p.x * uTiltWUm + uTiltY * 1e-3 * p.y * uTiltWUm);
      float phi = (6.28318530718 / uLambdaUm) * (opdCirc + opdTilt);

      vec2 s = vec2(uTiltX, uTiltY) * uSpotShift;
      float e1 = exp(-r2 / (uBeamW * uBeamW));
      float e2 = exp(-dot(p - s, p - s) / (uBeamW * uBeamW));
      float intensity = 0.25 * (e1 * e1 + e2 * e2 + 2.0 * e1 * e2 * cos(phi));

      vec3 col = uColor * (0.04 + 1.15 * intensity);
      // Subtle frosted glass vignette
      col *= smoothstep(1.0, 0.85, sqrt(r2));
      gl_FragColor = vec4(col, 1.0);
    }
  `
});

// Double-sided translucent screen so fringes are visible from both front & back
const screenFront = new THREE.Mesh(new THREE.PlaneGeometry(0.23, 0.23), fringeShaderMat);
screenFront.position.set(BS_POS.x, AXIS_Y, SCREEN_Z + 0.009);
benchGroup.add(screenFront);

const screenBack = new THREE.Mesh(new THREE.PlaneGeometry(0.23, 0.23), fringeShaderMat);
screenBack.position.set(BS_POS.x, AXIS_Y, SCREEN_Z - 0.009);
screenBack.rotation.y = Math.PI;
benchGroup.add(screenBack);

// -------------------------------------------------------------------------
// 6) Dynamic 3D Laser Ray Paths (Shows misalignment ray deflection!)
// -------------------------------------------------------------------------
const rayGroup = new THREE.Group();
scene.add(rayGroup);

function makeRayCylinder(colorHex = 0xff3333) {
  const geo = new THREE.CylinderGeometry(0.0032, 0.0032, 1, 10);
  const mat = new THREE.MeshBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity: 0.82
  });
  const mesh = new THREE.Mesh(geo, mat);
  rayGroup.add(mesh);
  return mesh;
}

const rayLaserToBS = makeRayCylinder();
const rayBSToM1 = makeRayCylinder();
const rayM1ToBS = makeRayCylinder();
const rayBSToScreen1 = makeRayCylinder();
const rayBSToM2 = makeRayCylinder();
const rayM2ToBS = makeRayCylinder();
const rayBSToScreen2 = makeRayCylinder();

// Subtle diverging interference cone from BS toward the observation screen
const coneLen = SCREEN_Z - BS_POS.z - 0.015;
const beamConeMat = new THREE.MeshBasicMaterial({
  color: 0xff3333,
  transparent: true,
  opacity: 0.09,
  side: THREE.DoubleSide,
  depthWrite: false
});
const beamCone = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.108, coneLen, 32, 1, true), beamConeMat);
beamCone.rotation.x = Math.PI / 2;
beamCone.position.set(BS_POS.x, AXIS_Y, BS_POS.z + coneLen / 2);
rayGroup.add(beamCone);

function positionRay(mesh, pA, pB) {
  const dir = new THREE.Vector3().subVectors(pB, pA);
  const len = dir.length();
  mesh.position.copy(pA).addScaledVector(dir, 0.5);
  mesh.scale.set(1, len, 1);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
}

// -------------------------------------------------------------------------
// 7) 3D In-World Lab Monitor & Interactive VR Control Console
// -------------------------------------------------------------------------
// A large 3D holographic/lab monitor next to the bench for VR viewing
const monitorCanvas = document.createElement('canvas');
monitorCanvas.width = 640;
monitorCanvas.height = 440;
const mctx = monitorCanvas.getContext('2d');
const monitorTex = new THREE.CanvasTexture(monitorCanvas);
applySRGB(monitorTex);

const monitorGroup = new THREE.Group();
monitorGroup.position.set(0.84, 1.38, -0.78);
monitorGroup.rotation.y = -0.52;
scene.add(monitorGroup);

// Floor stand for 3D lab monitor
const monStandPole = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.022, 1.38, 16), anodizedDark);
monStandPole.position.set(0.84, 0.69, -0.78);
scene.add(monStandPole);
const monStandBase = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.16, 0.02, 24), legMat);
monStandBase.position.set(0.84, 0.01, -0.78);
scene.add(monStandBase);

const monitorBezel = new THREE.Mesh(
  new THREE.BoxGeometry(0.76, 0.53, 0.025),
  new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.4, metalness: 0.6 })
);
monitorGroup.add(monitorBezel);

const monitorScreen = new THREE.Mesh(
  new THREE.PlaneGeometry(0.72, 0.495),
  new THREE.MeshBasicMaterial({ map: monitorTex })
);
monitorScreen.position.z = 0.014;
monitorGroup.add(monitorScreen);

// Interactive 3D VR Control Console on left side of optical table
const vrConsoleGroup = new THREE.Group();
vrConsoleGroup.position.set(-0.88, 1.24, -0.18);
vrConsoleGroup.rotation.y = 0.56;
vrConsoleGroup.rotation.x = -0.22;
scene.add(vrConsoleGroup);

const conStandPole = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.02, 1.22, 16), anodizedDark);
conStandPole.position.set(-0.88, 0.61, -0.18);
scene.add(conStandPole);
const conStandBase = new THREE.Mesh(new THREE.CylinderGeometry(0.13, 0.15, 0.02, 24), legMat);
conStandBase.position.set(-0.88, 0.01, -0.18);
scene.add(conStandBase);

const consoleBoard = new THREE.Mesh(
  new THREE.BoxGeometry(0.56, 0.48, 0.02),
  new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.45, metalness: 0.5 })
);
vrConsoleGroup.add(consoleBoard);

const vrInteractiveMeshes = [];
function addVRButton(label, x, y, w, h, color, onPress, continuous = false) {
  const c = document.createElement('canvas');
  c.width = 256; c.height = 96;
  const ctx = c.getContext('2d');
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, 256, 96);
  ctx.strokeStyle = 'rgba(255,255,255,0.45)';
  ctx.lineWidth = 6;
  ctx.strokeRect(3, 3, 250, 90);
  ctx.fillStyle = '#ffffff';
  ctx.font = 'bold 34px system-ui, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, 128, 48);

  const tex = new THREE.CanvasTexture(c);
  applySRGB(tex);
  const mesh = new THREE.Mesh(
    new THREE.BoxGeometry(w, h, 0.018),
    new THREE.MeshStandardMaterial({ map: tex, roughness: 0.35 })
  );
  mesh.position.set(x, y, 0.016);
  mesh.userData = { label, onPress, continuous, baseScale: 1 };
  vrConsoleGroup.add(mesh);
  vrInteractiveMeshes.push(mesh);
  return mesh;
}

// Populate 3D VR Console Buttons
addVRButton('Tilt X −', -0.16, 0.14, 0.18, 0.065, '#1e3a8a', () => adjustParam('tiltX', -0.05), true);
addVRButton('Tilt X +',  0.16, 0.14, 0.18, 0.065, '#1e3a8a', () => adjustParam('tiltX',  0.05), true);
addVRButton('Tilt Y −', -0.16, 0.055, 0.18, 0.065, '#1e3a8a', () => adjustParam('tiltY', -0.05), true);
addVRButton('Tilt Y +',  0.16, 0.055, 0.18, 0.065, '#1e3a8a', () => adjustParam('tiltY',  0.05), true);
addVRButton('Δd −0.1',  -0.16, -0.03, 0.18, 0.065, '#0f766e', () => adjustParam('disp', -0.08), true);
addVRButton('Δd +0.1',   0.16, -0.03, 0.18, 0.065, '#0f766e', () => adjustParam('disp',  0.08), true);
addVRButton('λ Cycle',  -0.16, -0.125, 0.18, 0.065, '#6d28d9', () => cycleWavelength(), false);
addVRButton('PSI Recon', 0.16, -0.125, 0.18, 0.065, '#0284c7', () => triggerPSICapture(), false);
addVRButton('Log Data', -0.16, -0.20, 0.18, 0.055, '#059669', () => logCurrentMeasurement(), false);
addVRButton('Misalign',  0.0,  -0.20, 0.13, 0.055, '#b45309', () => misalignLab(), false);
addVRButton('Align 0',   0.16, -0.20, 0.13, 0.055, '#334155', () => alignLab(), false);

// WebXR Controllers + Laser Pointers
const XRControllerModelFactoryCtor = THREE.XRControllerModelFactory || window.XRControllerModelFactory;
const controllerModelFactory = XRControllerModelFactoryCtor ? new XRControllerModelFactoryCtor() : null;
const xrControllers = [];
const activeControllerPress = { 0: null, 1: null };
const raycaster = new THREE.Raycaster();
const tempMatrix = new THREE.Matrix4();

for (let i = 0; i < 2; i++) {
  const controller = renderer.xr.getController(i);
  const lineGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(0, 0, 0),
    new THREE.Vector3(0, 0, -2.5)
  ]);
  const line = new THREE.Line(lineGeo, new THREE.LineBasicMaterial({ color: 0x38bdf8 }));
  controller.add(line);

  controller.addEventListener('selectstart', () => {
    tempMatrix.identity().extractRotation(controller.matrixWorld);
    raycaster.ray.origin.setFromMatrixPosition(controller.matrixWorld);
    raycaster.ray.direction.set(0, 0, -1).applyMatrix4(tempMatrix);
    const hits = raycaster.intersectObjects(vrInteractiveMeshes, false);
    if (hits.length > 0) {
      const hitMesh = hits[0].object;
      hitMesh.userData.onPress();
      activeControllerPress[i] = hitMesh;
    }
  });
  controller.addEventListener('selectend', () => {
    activeControllerPress[i] = null;
  });

  cameraRig.add(controller);
  xrControllers.push(controller);

  const grip = renderer.xr.getControllerGrip(i);
  if (controllerModelFactory) {
    grip.add(controllerModelFactory.createControllerModel(grip));
  }
  cameraRig.add(grip);
}

// =========================================================================
// 4. 2D CANVASES (FRINGE DETECTOR, RECONSTRUCTION, 1D PROFILE, 3D MONITOR)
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
  const data = fImg.data;
  const [cr, cg, cb] = wavelengthToRGB(state.lambdaNm);

  for (let py = 0; py < h; py++) {
    const v = -((py / (h - 1)) * 2.0 - 1.0);
    for (let px = 0; px < w; px++) {
      const u = (px / (w - 1)) * 2.0 - 1.0;
      const idx = (py * w + px) * 4;
      if (u * u + v * v > 0.96) {
        data[idx] = 8; data[idx + 1] = 12; data[idx + 2] = 20; data[idx + 3] = 255;
        continue;
      }
      const res = computeOpticsAt(u, v);
      const lum = 0.04 + 1.05 * res.intensity;
      data[idx]     = Math.min(255, Math.round(cr * lum * 255));
      data[idx + 1] = Math.min(255, Math.round(cg * lum * 255));
      data[idx + 2] = Math.min(255, Math.round(cb * lum * 255));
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
        const norm = (wrapped[gIdx] + Math.PI) / (2.0 * Math.PI);
        const [r, g, b] = scientificColormap(norm);
        data[idx] = r; data[idx + 1] = g; data[idx + 2] = b; data[idx + 3] = 255;
      } else if (state.reconMode === 'unwrapped') {
        const norm = (unwrapped[gIdx] - minU) / spanU;
        const [r, g, b] = scientificColormap(norm);
        data[idx] = r; data[idx + 1] = g; data[idx + 2] = b; data[idx + 3] = 255;
      } else {
        const val = reconIntensity[gIdx];
        data[idx]     = Math.min(255, Math.round(cr * (0.04 + 1.05 * val) * 255));
        data[idx + 1] = Math.min(255, Math.round(cg * (0.04 + 1.05 * val) * 255));
        data[idx + 2] = Math.min(255, Math.round(cb * (0.04 + 1.05 * val) * 255));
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

  // Baseline grid
  pCtx.strokeStyle = 'rgba(148,163,184,0.16)';
  pCtx.lineWidth = 1;
  pCtx.beginPath();
  pCtx.moveTo(0, h * 0.5); pCtx.lineTo(w, h * 0.5);
  pCtx.moveTo(w * 0.5, 0); pCtx.lineTo(w * 0.5, h);
  pCtx.stroke();

  // Plot Intensity I(x) at y = 0
  const [cr, cg, cb] = wavelengthToRGB(state.lambdaNm);
  pCtx.strokeStyle = `rgb(${Math.round(cr * 255)}, ${Math.round(cg * 255)}, ${Math.round(cb * 255)})`;
  pCtx.lineWidth = 2;
  pCtx.beginPath();
  for (let px = 0; px < w; px++) {
    const u = ((px / (w - 1)) * 2.0 - 1.0) * 0.88;
    const { intensity } = computeOpticsAt(u, 0);
    const py = h - 8 - intensity * (h - 16);
    if (px === 0) pCtx.moveTo(px, py); else pCtx.lineTo(px, py);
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
  pCtx.strokeStyle = '#38bdf8';
  pCtx.lineWidth = 1.6;
  pCtx.setLineDash([4, 3]);
  pCtx.beginPath();
  for (let i = 0; i < N; i++) {
    const px = (i / (N - 1)) * w;
    const norm = (reconBuffers.unwrapped[midRow + i] - minR) / span;
    const py = h - 8 - norm * (h - 16);
    if (i === 0) pCtx.moveTo(px, py); else pCtx.lineTo(px, py);
  }
  pCtx.stroke();
  pCtx.setLineDash([]);
}

function renderVR3DMonitor() {
  const W = monitorCanvas.width;
  const H = monitorCanvas.height;
  mctx.fillStyle = '#090f1d';
  mctx.fillRect(0, 0, W, H);

  mctx.fillStyle = '#38bdf8';
  mctx.font = 'bold 20px system-ui, sans-serif';
  mctx.fillText('MICHELSON INTERFEROMETER • LIVE TELEMETRY', 20, 32);

  // Draw detector and recon previews onto 3D monitor
  mctx.drawImage(fringeCanvas, 20, 52, 240, 240);
  mctx.drawImage(reconCanvas, 280, 52, 240, 240);

  mctx.fillStyle = '#94a3b8';
  mctx.font = 'bold 14px monospace';
  mctx.fillText('OBSERVED FRINGES', 20, 312);
  mctx.fillText(state.reconMode.toUpperCase() + ' PHASE', 280, 312);

  const m = getLabMetrics();
  mctx.fillStyle = m.status === 'ALIGNED' ? '#34d399' : (m.status === 'NEAR ALIGN' ? '#fbbf24' : '#f87171');
  mctx.font = 'bold 22px monospace';
  mctx.fillText(`STATUS: ${m.status}`, 20, 355);

  mctx.fillStyle = '#e2e8f0';
  mctx.font = '18px monospace';
  mctx.fillText(`λ = ${state.lambdaNm.toFixed(1)} nm   Δd = ${state.dispUm.toFixed(3)} μm`, 20, 390);
  mctx.fillText(`Tilt: (${state.tiltX.toFixed(2)}, ${state.tiltY.toFixed(2)}) mrad   Vis: ${(m.visibility * 100).toFixed(0)}%`, 20, 420);

  monitorTex.needsUpdate = true;
}

// =========================================================================
// 5. SYNCHRONIZATION: 3D OPTICS + UI + RECONSTRUCTION
// =========================================================================
function syncAll(usePSI = false) {
  const [cr, cg, cb] = wavelengthToRGB(state.lambdaNm);
  const beamColor = new THREE.Color(cr, cg, cb);

  // Update 3D Shader uniforms
  fringeUniforms.uColor.value.copy(beamColor);
  fringeUniforms.uDispUm.value = state.dispUm;
  fringeUniforms.uLambdaUm.value = state.lambdaNm * 0.001;
  fringeUniforms.uTiltX.value = state.tiltX;
  fringeUniforms.uTiltY.value = state.tiltY;

  // Update laser glow & beam colors
  laserEmitterGlow.material.color.copy(beamColor);
  laserGlowLight.color.copy(beamColor);
  rayGroup.children.forEach(r => r.material.color.copy(beamColor));
  rayGroup.visible = state.showRays;

  // Physical 3D translation of M1 carriage (exaggerated subtly so micrometer travel is visible)
  const visualOffsetM = state.dispUm * 0.0012;
  m1Carriage.position.x = M1_BASE_X + visualOffsetM;
  microThimble.rotation.x = state.dispUm * 0.6;

  // Physical 3D kinematic tilt of M2 (exaggerated 14x visually for clear alignment feedback)
  m2TiltGroup.rotation.x = -state.tiltY * 0.014;
  m2TiltGroup.rotation.y = state.tiltX * 0.014;
  knobPitch.rotation.z = state.tiltY * 2.5;
  knobYaw.rotation.z = state.tiltX * 2.5;

  // Dynamic 3D laser ray tracing
  const pLaser = new THREE.Vector3(LASER_X + 0.128, AXIS_Y, BS_POS.z);
  const pM1 = new THREE.Vector3(M1_BASE_X + visualOffsetM - 0.014, AXIS_Y, BS_POS.z);
  const pM2 = new THREE.Vector3(BS_POS.x, AXIS_Y, M2_Z + 0.012);
  const pScreen1 = new THREE.Vector3(BS_POS.x, AXIS_Y, SCREEN_Z - 0.009);
  // Reflected ray from tilted M2 deflects by 2*tilt angle
  const deflX = Math.tan(state.tiltX * 0.025) * (SCREEN_Z - M2_Z);
  const deflY = Math.tan(state.tiltY * 0.025) * (SCREEN_Z - M2_Z);
  const pBSReturn2 = new THREE.Vector3(BS_POS.x + deflX * 0.48, AXIS_Y + deflY * 0.48, BS_POS.z);
  const pScreen2 = new THREE.Vector3(BS_POS.x + deflX, AXIS_Y + deflY, SCREEN_Z - 0.009);

  positionRay(rayLaserToBS, pLaser, BS_POS);
  positionRay(rayBSToM1, BS_POS, pM1);
  positionRay(rayM1ToBS, pM1, BS_POS);
  positionRay(rayBSToScreen1, BS_POS, pScreen1);
  positionRay(rayBSToM2, BS_POS, pM2);
  positionRay(rayM2ToBS, pM2, pBSReturn2);
  positionRay(rayBSToScreen2, pBSReturn2, pScreen2);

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
  alignText.textContent = `${m.status} • ${visPct}% Vis`;
  alignDot.style.background = m.status === 'ALIGNED' ? 'var(--good)' : (m.status === 'NEAR ALIGN' ? 'var(--warn)' : 'var(--bad)');
  document.getElementById('opd-pill').textContent = `OPD₀: ${(2 * state.dispUm).toFixed(2)} μm (${m.centerOrder.toFixed(2)} λ)`;

  // Run Phase & Fringe Reconstruction
  runReconstruction(usePSI, usePSI);

  document.getElementById('lbl-vis').textContent = `V = ${m.visibility.toFixed(2)}`;
  document.getElementById('met-rings').textContent = m.ringCount.toFixed(2);
  document.getElementById('met-icenter').textContent = m.centerIntensity.toFixed(2);
  document.getElementById('met-rmse').textContent = reconBuffers.rmse.toFixed(4);
  document.getElementById('lbl-phase-span').textContent = `Δφ = ${reconBuffers.phaseSpanRad.toFixed(1)} rad`;

  render2DFringeCanvas();
  render2DReconstructionCanvas();
  render1DProfileCanvas();
  renderVR3DMonitor();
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

function triggerPSICapture() {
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
    document.getElementById('log-calc').textContent = 'Log ≥ 2 aligned points at different Δd to compute λ_est = 2·Δ(Δd) / ΔN_center.';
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
        `Aligned span: Δ(Δd) = <b>${deltaD.toFixed(3)} μm</b>, ΔN_center = <b>${dN.toFixed(2)} fringes</b> → λ_est = <b>${estNm.toFixed(1)} nm</b>`;
    }
  } else {
    document.getElementById('log-calc').textContent =
      'Log ≥ 2 aligned points at the same λ and different Δd to compute λ_est = 2·Δ(Δd) / ΔN_center.';
  }
}

function exportCSV() {
  if (state.logs.length === 0) return;
  const headers = ['Trial', 'Lambda_nm', 'Disp_um', 'TiltX_mrad', 'TiltY_mrad', 'Center_Intensity', 'Visibility', 'Rings_N', 'Max_OPD_Waves', 'PSI_RMSE', 'Status'];
  const lines = [headers.join(',')];
  state.logs.forEach(r => {
    lines.push([
      r.index, r.lambdaNm.toFixed(1), r.dispUm.toFixed(3), r.tiltX.toFixed(2),
      r.tiltY.toFixed(2), r.iCenter.toFixed(4), r.visibility.toFixed(4),
      r.rings.toFixed(3), r.maxOpdWaves.toFixed(3), r.rmse.toFixed(5), r.status
    ].join(','));
  });
  const blob = new Blob([lines.join('\n')], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'michelson_interferometer_log.csv';
  a.click();
  URL.revokeObjectURL(url);
}

// =========================================================================
// 7. DOM EVENT LISTENERS
// =========================================================================
document.getElementById('slider-tilt-x').addEventListener('input', e => {
  const v = parseFloat(e.target.value);
  state.tiltX = Math.abs(v) <= 0.03 ? 0 : v;
  syncAll(false);
});
document.getElementById('slider-tilt-y').addEventListener('input', e => {
  const v = parseFloat(e.target.value);
  state.tiltY = Math.abs(v) <= 0.03 ? 0 : v;
  syncAll(false);
});
document.getElementById('btn-zero-tx').addEventListener('click', () => { state.tiltX = 0; syncAll(false); });
document.getElementById('btn-zero-ty').addEventListener('click', () => { state.tiltY = 0; syncAll(false); });
document.getElementById('slider-disp').addEventListener('input', e => {
  if (state.psiRunning) return;
  state.dispUm = parseFloat(e.target.value);
  syncAll(false);
});
document.getElementById('slider-lambda').addEventListener('input', e => { state.lambdaNm = parseFloat(e.target.value); syncAll(false); });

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
    renderVR3DMonitor();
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
});

document.getElementById('btn-align-zero').addEventListener('click', alignLab);
document.getElementById('btn-misalign').addEventListener('click', misalignLab);
document.getElementById('btn-toggle-rays').addEventListener('click', e => {
  state.showRays = !state.showRays;
  e.target.textContent = state.showRays ? 'Rays: ON' : 'Rays: OFF';
  syncAll(false);
});

document.getElementById('btn-run-psi').addEventListener('click', triggerPSICapture);
document.getElementById('btn-log-left').addEventListener('click', logCurrentMeasurement);
document.getElementById('btn-log-row').addEventListener('click', logCurrentMeasurement);
document.getElementById('btn-export-csv').addEventListener('click', exportCSV);
document.getElementById('btn-clear-log').addEventListener('click', () => { state.logs = []; renderLogTable(); });

document.getElementById('btn-collapse-log').addEventListener('click', e => {
  const drawer = document.getElementById('log-drawer');
  drawer.classList.toggle('collapsed');
  e.target.textContent = drawer.classList.contains('collapsed') ? 'Expand' : 'Collapse';
});

document.getElementById('btn-toggle-hud').addEventListener('click', () => {
  const left = document.getElementById('panel-left');
  const right = document.getElementById('panel-right');
  const hidden = left.style.display === 'none';
  left.style.display = hidden ? '' : 'none';
  right.style.display = hidden ? '' : 'none';
});

document.getElementById('btn-reset-cam').addEventListener('click', () => {
  camera.position.set(0.55, 1.62, 0.92);
  controls.target.set(0, 1.05, -0.45);
  controls.update();
});

window.addEventListener('keydown', e => {
  if (e.code === 'Space' && e.target.tagName !== 'INPUT' && e.target.tagName !== 'BUTTON') {
    e.preventDefault();
    logCurrentMeasurement();
  }
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// =========================================================================
// 8. ANIMATION LOOP (DESKTOP + WEBXR)
// =========================================================================
let lastTime = performance.now();
let scanDir = 1;

syncAll(false);
window.__labBooted = true;
const bootBanner = document.getElementById('boot-banner');
if (bootBanner) bootBanner.style.display = 'none';

renderer.setAnimationLoop((now) => {
  const dt = Math.min(0.05, (now - lastTime) / 1000);
  lastTime = now;

  if (state.autoScan && !state.psiRunning) {
    state.dispUm += scanDir * dt * 1.35;
    if (state.dispUm >= 24.0) { state.dispUm = 24.0; scanDir = -1; }
    if (state.dispUm <= -24.0) { state.dispUm = -24.0; scanDir = 1; }
    state.dispUm = +state.dispUm.toFixed(3);
    syncAll(false);
  }

  // Reset VR button hover scales
  vrInteractiveMeshes.forEach(m => m.scale.setScalar(1.0));

  // Handle held VR controller triggers & hover highlight
  if (renderer.xr.isPresenting) {
    xrControllers.forEach((ctrl, i) => {
      tempMatrix.identity().extractRotation(ctrl.matrixWorld);
      raycaster.ray.origin.setFromMatrixPosition(ctrl.matrixWorld);
      raycaster.ray.direction.set(0, 0, -1).applyMatrix4(tempMatrix);
      const hits = raycaster.intersectObjects(vrInteractiveMeshes, false);
      if (hits.length > 0) hits[0].object.scale.setScalar(1.08);

      const btn = activeControllerPress[i];
      if (btn && btn.userData.continuous) {
        btn.userData.onPress();
      }
    });
  } else {
    controls.update();
  }

  renderer.render(scene, camera);
});
})();
