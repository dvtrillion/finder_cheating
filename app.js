const APP_VERSION = 'v.1.3.0';
const FIREBASE_DB_URL = 'https://ai-cheating-detect-default-rtdb.firebaseio.com/';
const ADMIN_PASSCODE = '0000';
const isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);

const LensAI = (() => {
  const STORAGE_KEY = 'lens_pinpoint_memory_v4';
  let posPrototypes = new Array();
  let negPrototypes = new Array();
  let posRawPatches = new Array();
  let negRawPatches = new Array();
  let luxRgbMemory = new Array();
  let pendingItems = new Array();

  function extractCompactFeature(patch32, dx = 0, dy = 0) {
    const cx = 15.5 + dx, cy = 15.5 + dy;
    let cSum = 0, cCnt = 0, cR = 0, cG = 0, cB = 0;
    let r1Sum = 0, r1Cnt = 0, r1R = 0, r1G = 0, r1B = 0;
    let r2Sum = 0, r2Cnt = 0;
    let maxDispersion = 0;

    for (let y = 8; y < 24; y++) {
      for (let x = 8; x < 24; x++) {
        const d = Math.hypot(x - cx, y - cy);
        if (d > 7.5) continue;
        const idx = (y * 32 + x) * 3;
        const r = patch32[idx], g = patch32[idx + 1], b = patch32[idx + 2];
        const lum = (r + g + b) / 3;
        const disp = Math.max(r, g, b) - Math.min(r, g, b);
        if (disp > maxDispersion) maxDispersion = disp;

        if (d <= 1.8) {
          cSum += lum; cR += r; cG += g; cB += b; cCnt++;
        } else if (d <= 3.8) {
          r1Sum += lum; r1R += r; r1G += g; r1B += b; r1Cnt++;
        } else {
          r2Sum += lum; r2Cnt++;
        }
      }
    }

    const cLum = cSum / Math.max(1, cCnt);
    const r1Lum = r1Sum / Math.max(1, r1Cnt);
    const r2Lum = r2Sum / Math.max(1, r2Cnt);

    const cTot = Math.max(0.01, cR + cG + cB);
    const r1Tot = Math.max(0.01, r1R + r1G + r1B);
    const cr = cR / cTot, cg = cG / cTot, cb = cB / cTot;
    const rr = r1R / r1Tot, rg = r1G / r1Tot, rb = r1B / r1Tot;

    const prismDist = Math.hypot(cr - rr, cg - rg, cb - rb);
    const coreContrast = Math.max(0, cLum - r1Lum);
    const outerContrast = Math.max(0, cLum - r2Lum);

    return new Float32Array(new Array(
      cLum, r1Lum, r2Lum,
      coreContrast, outerContrast,
      prismDist * 2.5, maxDispersion,
      cr, cg, cb, rr, rg, rb
    ));
  }
  function cosineSimilarity(a, b) {
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    return dot / (Math.sqrt(na * nb) + 1e-6);
  }

  function rebuildPrototypes() {
    posPrototypes = new Array();
    negPrototypes = new Array();
    const shifts = new Array(new Array(0, 0), new Array(-1, 0), new Array(1, 0), new Array(0, -1), new Array(0, 1));
    for (const p of posRawPatches) {
      if (p.length === 13) { posPrototypes.push(p); continue; }
      for (const s of shifts) posPrototypes.push(extractCompactFeature(p, s[0], s[1]));
    }
    for (const p of negRawPatches) {
      if (p.length === 13) { negPrototypes.push(p); continue; }
      for (const s of shifts) negPrototypes.push(extractCompactFeature(p, s[0], s[1]));
    }
  }

  function predictPatch(patchFloat32, meta = {}) {
    const f = extractCompactFeature(patchFloat32, 0, 0);
    const coreContrast = f[3], outerContrast = f[4], prismDist = f[5], maxDisp = f[6];
    const spatialPrism = meta.prismShift || 0;

    let baseScore = 0.48
      + Math.min(0.24, coreContrast * 0.65)
      + Math.min(0.14, outerContrast * 0.35)
      + Math.min(0.16, prismDist * 0.32 + spatialPrism * 0.85)
      + Math.min(0.08, maxDisp * 0.18);

    if (f[2] > 0.55) baseScore -= 0.22;

    let maxPosSim = 0, maxNegSim = 0;
    for (const proto of posPrototypes) {
      const sim = cosineSimilarity(f, proto);
      if (sim > maxPosSim) maxPosSim = sim;
    }
    for (const proto of negPrototypes) {
      const sim = cosineSimilarity(f, proto);
      if (sim > maxNegSim) maxNegSim = sim;
    }

    let adjustment = 0;
    if (maxPosSim > 0.94) adjustment += (maxPosSim - 0.94) * 3.2;
    if (maxNegSim > 0.95 && maxNegSim > maxPosSim) {
      adjustment -= (maxNegSim - 0.95) * 6.5;
    }

    return Math.max(0.01, Math.min(0.99, baseScore + adjustment));
  }

  function recommendRgbForLux(currentLux, mode) {
    if (luxRgbMemory.length === 0) {
      if (mode === 'off' || currentLux < 35) return { r: 2.3, g: 0.0, b: 0.0, contrast: 2.0, learned: false };
      if (currentLux < 85) return { r: 1.8, g: 0.4, b: 1.9, contrast: 1.6, learned: false };
      return { r: 1.5, g: 0.5, b: 1.7, contrast: 1.4, learned: false };
    }
    let wSum = 0, rAcc = 0, gAcc = 0, bAcc = 0, cAcc = 0;
    for (const item of luxRgbMemory) {
      const luxDist = Math.abs((item.lux || 50) - currentLux);
      const modeBonus = (item.flashMode === mode) ? 1.5 : 0.7;
      const weight = modeBonus / (1 + Math.pow(luxDist / 22, 2));
      wSum += weight;
      rAcc += (item.r ?? 1.0) * weight;
      gAcc += (item.g ?? 1.0) * weight;
      bAcc += (item.b ?? 1.0) * weight;
      cAcc += (item.contrast ?? 1.0) * weight;
    }
    return {
      r: Number((rAcc / wSum).toFixed(1)),
      g: Number((gAcc / wSum).toFixed(1)),
      b: Number((bAcc / wSum).toFixed(1)),
      contrast: Number((cAcc / wSum).toFixed(1)),
      learned: true
    };
  }

  async function trainWithUserSamples() {
    rebuildPrototypes();
    saveLocal();
    return true;
  }

  function saveLocal() {
    try {
      const cPos = posRawPatches.slice(-30).map(s => Array.from(s).map(v => Number(v.toFixed(2))));
      const cNeg = negRawPatches.slice(-30).map(s => Array.from(s).map(v => Number(v.toFixed(2))));
      const cLux = luxRgbMemory.slice(-60);
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ pos: cPos, neg: cNeg, luxRgb: cLux }));
    } catch (e) {}
  }

  function loadLocal() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const p = JSON.parse(raw);
      if (Array.isArray(p.pos)) posRawPatches = p.pos.map(a => new Float32Array(a));
      if (Array.isArray(p.neg)) negRawPatches = p.neg.map(a => new Float32Array(a));
      if (Array.isArray(p.luxRgb)) luxRgbMemory = p.luxRgb;
      rebuildPrototypes();
    } catch (e) {}
  }

  async function trackAndFetchVisitors() {
    const cleanUrl = FIREBASE_DB_URL.replace(/\/$/, '');
    const todayKey = 'lens_ai_visited_' + new Date().toISOString().slice(0, 10);
    try {
      const res = await fetch(cleanUrl + '/visitor_count.json');
      let current = 0;
      if (res.ok) { const val = await res.json(); if (typeof val === 'number' && val >= 0) current = val; }
      if (!localStorage.getItem(todayKey)) {
        current += 1; localStorage.setItem(todayKey, '1');
        await fetch(cleanUrl + '/visitor_count.json', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(current) });
      }
      return current;
    } catch (e) { return null; }
  }

  async function submitToPendingQueue(patchFloat32, isPositive, senderRole = 'user', thumbDataUrl = '', meta = {}) {
    const cleanUrl = FIREBASE_DB_URL.replace(/\/$/, '');
    try {
      const compactPatch = Array.from(patchFloat32).map(v => Number(v.toFixed(2)));
      await fetch(cleanUrl + '/pending_samples.json', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          type: isPositive ? 'pos' : 'neg', sender: senderRole, thumb: thumbDataUrl || '',
          p32: compactPatch, meta: meta, os: isIOS ? 'ios' : 'android', t: Date.now()
        })
      });
    } catch (e) {}
  }

  async function publishSamplesToCloud() {
    const cleanUrl = FIREBASE_DB_URL.replace(/\/$/, '');
    const baseApi = (backendUrl || DEFAULT_BACKEND_URL).replace(/\/api\/v1\/detect-camera\/?$/, '');
    try {
      const safeNum = (v, def = 0) => (typeof v === 'number' && Number.isFinite(v)) ? Number(v.toFixed(3)) : def;
      const toFeatures = (patches) => patches.slice(-300).map(p => {
        const feat = p.length === 13 ? p : extractCompactFeature(p, 0, 0);
        const out = [];
        for (let i = 0; i < feat.length; i++) out.push(safeNum(feat[i], 0));
        return out;
      });

      const cPos = toFeatures(posRawPatches);
      const cNeg = toFeatures(negRawPatches);
      const cLux = luxRgbMemory.slice(-300).map(item => ({
        lux: safeNum(item && item.lux, 50),
        r: safeNum(item && item.r, 1.0),
        g: safeNum(item && item.g, 1.0),
        b: safeNum(item && item.b, 1.0),
        contrast: safeNum(item && item.contrast, 1.0),
        flashMode: String((item && item.flashMode) || 'ramp')
      }));

      const payloadObj = { pos: cPos, neg: cNeg, luxRgb: cLux, updatedAt: Date.now() };
      const bodyStr = JSON.stringify(payloadObj);
      const headers = { 'Content-Type': 'application/json' };

      const [fbRes] = await Promise.all([
        fetch(cleanUrl + '/cnn_dataset.json', { method: 'PUT', headers, body: bodyStr }),
        fetch(baseApi + '/api/v1/dataset', { method: 'POST', headers, body: bodyStr }).catch(() => null)
      ]);

      return fbRes && fbRes.ok;
    } catch (e) {
      return false;
    }
  }

  async function loadFromCloudAndInit() {
    loadLocal();
    const cleanUrl = FIREBASE_DB_URL.replace(/\/$/, '');
    const baseApi = (backendUrl || DEFAULT_BACKEND_URL).replace(/\/api\/v1\/detect-camera\/?$/, '');
    try {
      let p = null;
      const srvRes = await fetch(baseApi + '/api/v1/dataset').catch(() => null);
      if (srvRes && srvRes.ok) {
        const json = await srvRes.json();
        if (json && json.data && ((json.data.pos && json.data.pos.length) || (json.data.neg && json.data.neg.length))) {
          p = json.data;
        }
      }
      if (!p) {
        const fbRes = await fetch(cleanUrl + '/cnn_dataset.json');
        if (fbRes.ok) p = await fbRes.json();
      }
      if (p) {
        if (Array.isArray(p.pos)) posRawPatches = p.pos.map(a => new Float32Array(a));
        if (Array.isArray(p.neg)) negRawPatches = p.neg.map(a => new Float32Array(a));
        if (Array.isArray(p.luxRgb)) luxRgbMemory = p.luxRgb;
        rebuildPrototypes();
        saveLocal();
      }
    } catch (e) {}
  }

  async function fetchPendingQueue() {
    const cleanUrl = FIREBASE_DB_URL.replace(/\/$/, '');
    try {
      const res = await fetch(cleanUrl + '/pending_samples.json');
      if (!res.ok) return new Array();
      const data = await res.json();
      const list = new Array();
      if (data) {
        for (const key of Object.keys(data)) {
          const item = data[key];
          if (item && Array.isArray(item.p32) && item.p32.length === 3072) {
            list.push({ id: key, type: item.type, sender: item.sender || 'user', thumb: item.thumb || '', p32: new Float32Array(item.p32), meta: item.meta || {}, os: item.os || 'unknown' });
          }
        }
      }
      pendingItems = list;
      return list;
    } catch (e) { return new Array(); }
  }

  async function removePendingItem(id) {
    const cleanUrl = FIREBASE_DB_URL.replace(/\/$/, '');
    try {
      await fetch(cleanUrl + '/pending_samples/' + id + '.json', { method: 'DELETE' });
      pendingItems = pendingItems.filter(item => item.id !== id);
    } catch (e) {}
  }

  function addSample(patchFloat32, isPositive, meta = null) {
    if (isPositive) {
      posRawPatches.push(new Float32Array(patchFloat32));
      if (meta && typeof meta.lux === 'number' && meta.rgb) {
        luxRgbMemory.push({
          lux: meta.lux,
          r: meta.rgb.r, g: meta.rgb.g, b: meta.rgb.b, contrast: meta.rgb.contrast,
          flashMode: meta.flashMode || 'ramp'
        });
      }
    } else {
      negRawPatches.push(new Float32Array(patchFloat32));
    }
    rebuildPrototypes();
    saveLocal();
  }

  async function resetAll() {
    posRawPatches = new Array(); negRawPatches = new Array();
    posPrototypes = new Array(); negPrototypes = new Array();
    luxRgbMemory = new Array();
    localStorage.removeItem(STORAGE_KEY);
    await publishSamplesToCloud();
  }

  return {
    loadFromCloudAndInit, predictPatch, recommendRgbForLux, trainWithUserSamples, trackAndFetchVisitors,
    submitToPendingQueue, publishSamplesToCloud, fetchPendingQueue, removePendingItem, addSample, resetAll,
    getCounts: () => ({ pos: posRawPatches.length, neg: negRawPatches.length, luxCount: luxRgbMemory.length, pending: pendingItems.length }),
    getPendingList: () => pendingItems
  };
})();

const video = document.getElementById('video');
const renderCanvas = document.getElementById('renderCanvas'), renderCtx = renderCanvas.getContext('2d', { alpha: false });
const canvas = document.getElementById('overlay'), ctx = canvas.getContext('2d');
const offCanvas = document.createElement('canvas'), offCtx = offCanvas.getContext('2d', { willReadFrequently: true });
const cnnCanvas = document.createElement('canvas'); cnnCanvas.width = 32; cnnCanvas.height = 32;
const cnnCtx = cnnCanvas.getContext('2d', { willReadFrequently: true });
const thumbCanvas = document.createElement('canvas'); thumbCanvas.width = 64; thumbCanvas.height = 64;
const thumbCtx = thumbCanvas.getContext('2d');
const recCanvas = document.createElement('canvas'), recCtx = recCanvas.getContext('2d');

const rGainSlider = document.getElementById('rGainSlider'), gGainSlider = document.getElementById('gGainSlider');
const bGainSlider = document.getElementById('bGainSlider'), contrastSlider = document.getElementById('contrastSlider');
const rGainVal = document.getElementById('rGainVal'), gGainVal = document.getElementById('gGainVal');
const bGainVal = document.getElementById('bGainVal'), contrastVal = document.getElementById('contrastVal');
const luxBadge = document.getElementById('luxBadge'), rgbHudBadge = document.getElementById('rgbHudBadge');

const visitorCountText = document.getElementById('visitorCountText');
const adminEntryBtn = document.getElementById('adminEntryBtn'), adminPanel = document.getElementById('adminPanel');
const tabTrainBtn = document.getElementById('tabTrainBtn'), tabReviewBtn = document.getElementById('tabReviewBtn');
const tabRgbBtn = document.getElementById('tabRgbBtn'), tabServerBtn = document.getElementById('tabServerBtn');
const trainModeBox = document.getElementById('trainModeBox'), reviewModeBox = document.getElementById('reviewModeBox');
const rgbModeBox = document.getElementById('rgbModeBox'), serverModeBox = document.getElementById('serverModeBox');
const backendUrlInput = document.getElementById('backendUrlInput'), mockIrBtn = document.getElementById('mockIrBtn'), mockRfBtn = document.getElementById('mockRfBtn');

const clockOverlay = document.getElementById('clockOverlay'), recTimerBadge = document.getElementById('recTimerBadge');
const uiPanel = document.getElementById('ui'), drawerHandle = document.getElementById('drawerHandle');
const toggleBtn = document.getElementById('toggleBtn'), flashModeBtn = document.getElementById('flashModeBtn');
const recBtn = document.getElementById('recBtn'), recLabel = document.getElementById('recLabel');
const statusEl = document.getElementById('status'), expSlider = document.getElementById('expSlider');
const minConfInput = document.getElementById('minConf'), intervalInput = document.getElementById('interval');
const intLabel = document.getElementById('intLabel'), aiSampleStat = document.getElementById('aiSampleStat');
const trainAiBtn = document.getElementById('trainAiBtn'), openReviewBtn = document.getElementById('openReviewBtn');
const adminModal = document.getElementById('adminModal'), pendingListEl = document.getElementById('pendingList');
const zoomModal = document.getElementById('zoomModal'), zoomImg = document.getElementById('zoomImg'), zoomMeta = document.getElementById('zoomMeta');

let rgbState = { r: 1.0, g: 1.0, b: 1.0, contrast: 1.0, isCustom: false };
let filterMode = 'normal';
let currentLux = 50, lastAutoLuxUpdate = 0, lastSweepUpdate = 0;
let lutR = new Uint8ClampedArray(256), lutG = new Uint8ClampedArray(256), lutB = new Uint8ClampedArray(256);
let currentVisitorCount = 0;
let isAdminMode = localStorage.getItem('lens_ai_is_admin') === 'true', adminSubMode = 'train';
const DEFAULT_BACKEND_URL = 'https://finder-cheating.onrender.com/api/v1/detect-camera';
let backendUrl = localStorage.getItem('lens_ai_backend_url') || DEFAULT_BACKEND_URL, mockIrActive = false, mockRfActive = false;
let isRunning = false, isBusyApplying = false, isRecording = false;
let mediaRecorder = null, recordedChunks = new Array(), recStartTime = 0, recElapsedText = '00:00', flashMode = 'ramp';
let stream = null, track = null, torchOn = false, torchSupported = false, torchChangeTime = 0;
let strobeTimer = null, animFrameId = null, offBaseline = null, offRgbBuf = null, temporalAvg = null, currGray = null;
let lastTargets = new Array(), latestCandidateItems = new Array(), trackHistory = new Array();
let lastDetectTime = 0, lastProcessTime = 0, lastAutoSubmitTime = 0, lastBackendSyncTime = 0;
let pulseStep = 0, touchStartY = 0, isConstantTorchMode = false, manualPin = null, peakPinPatch = null, peakPinScore = -1, peakPinMeta = null;

function getLuxCategory(lux) {
  if (lux <= 25) return '암흑';
  if (lux <= 65) return '저조도';
  if (lux <= 120) return '실내';
  if (lux <= 180) return '밝음';
  return '고조도';
}

function updateLuxHUD(lux) {
  currentLux = Number.isFinite(lux) ? Math.round(lux) : 50;
  luxBadge.textContent = '조도: ' + currentLux + ' (' + getLuxCategory(currentLux) + ')';
}

function rebuildColorLUT() {
  rgbState.r = Number(rGainSlider.value);
  rgbState.g = Number(gGainSlider.value);
  rgbState.b = Number(bGainSlider.value);
  rgbState.contrast = Number(contrastSlider.value);

  rGainVal.textContent = rgbState.r === 0 ? 'OFF (0.0x)' : rgbState.r.toFixed(1) + 'x';
  gGainVal.textContent = rgbState.g === 0 ? 'OFF (0.0x)' : rgbState.g.toFixed(1) + 'x';
  bGainVal.textContent = rgbState.b === 0 ? 'OFF (0.0x)' : rgbState.b.toFixed(1) + 'x';
  contrastVal.textContent = rgbState.contrast.toFixed(1) + 'x';

  rgbHudBadge.textContent = 'RGB: ' + rgbState.r.toFixed(1) + ' / ' + rgbState.g.toFixed(1) + ' / ' + rgbState.b.toFixed(1) + ' | C:' + rgbState.contrast.toFixed(1);

  rgbState.isCustom = (rgbState.r !== 1.0 || rgbState.g !== 1.0 || rgbState.b !== 1.0 || rgbState.contrast !== 1.0);
  const cutThreshold = (rgbState.contrast - 1.0) * 28;

  for (let i = 0; i < 256; i++) {
    const adjBase = Math.max(0, (i - cutThreshold) * rgbState.contrast);
    lutR[i] = Math.min(255, Math.round(adjBase * rgbState.r));
    lutG[i] = Math.min(255, Math.round(adjBase * rgbState.g));
    lutB[i] = Math.min(255, Math.round(adjBase * rgbState.b));
  }
}
rebuildColorLUT();

function applyRgbToPixel(r, g, b) {
  return new Array(lutR[r], lutG[g], lutB[b]);
}

function setActiveQuickButton(btnId) {
  const ids = new Array('qfAuto', 'qfNormal', 'qfNvg', 'qfIr', 'qfRgSweep', 'qfPrism');
  for (const id of ids) {
    const el = document.getElementById(id);
    if (el) el.classList.remove('active');
  }
  if (btnId) {
    const target = document.getElementById(btnId);
    if (target) target.classList.add('active');
  }
}

function applyFilterPresetValues(r, g, b, c) {
  rGainSlider.value = r;
  gGainSlider.value = g;
  bGainSlider.value = b;
  contrastSlider.value = c;
  rebuildColorLUT();
}

function updateRgSweep(now) {
  if (filterMode !== 'rgsweep') return;
  if (now - lastSweepUpdate < 55) return;
  lastSweepUpdate = now;
  const phase = (Math.sin((now / 3500) * Math.PI) + 1) * 0.5;
  const rVal = Number((2.5 * (1 - phase)).toFixed(1));
  const gVal = Number((2.5 * phase).toFixed(1));
  applyFilterPresetValues(rVal, gVal, 0.0, 1.8);
}

function applyAutoLuxPreset(force = false) {
  if (filterMode !== 'auto') return;
  const now = performance.now();
  if (!force && now - lastAutoLuxUpdate < 1200) return;
  lastAutoLuxUpdate = now;
  const rec = LensAI.recommendRgbForLux(currentLux, flashMode);
  applyFilterPresetValues(rec.r, rec.g, rec.b, rec.contrast);
}

document.getElementById('qfAuto').onclick = () => {
  filterMode = 'auto';
  setActiveQuickButton('qfAuto');
  applyAutoLuxPreset(true);
  statusEl.textContent = '[AI 자동 조도 필터] 현재 조도(' + currentLux + ')에 맞춰 최적 RGB 값을 자동 적용합니다.';
};

document.getElementById('qfNormal').onclick = () => {
  filterMode = 'normal';
  setActiveQuickButton('qfNormal');
  applyFilterPresetValues(1.0, 1.0, 1.0, 1.0);
  statusEl.textContent = '[기본 색감] 필터 없이 원본 화면과 AI 광학 검출을 실행합니다.';
};

document.getElementById('qfNvg').onclick = () => {
  filterMode = 'nvg';
  setActiveQuickButton('qfNvg');
  applyFilterPresetValues(0.0, 2.2, 0.0, 1.6);
  statusEl.textContent = '[야간투시 모드] 적·청 채널 차단(0.0x) + 녹색 광원 증폭이 적용되었습니다.';
};

document.getElementById('qfIr').onclick = () => {
  filterMode = 'ir';
  setActiveQuickButton('qfIr');
  applyFilterPresetValues(2.4, 0.0, 0.0, 2.2);
  statusEl.textContent = '[IR 강조 모드] 녹·청 채널 차단(0.0x) + 암부 컷으로 적외선 광원을 강조합니다.';
};

document.getElementById('qfRgSweep').onclick = () => {
  filterMode = 'rgsweep';
  setActiveQuickButton('qfRgSweep');
  lastSweepUpdate = 0;
  updateRgSweep(performance.now());
  statusEl.textContent = '[R↔G 자동 스윕] 블루(B) 차단 후 3.5초 주기로 적색↔녹색 최대 출력을 교차 스캔합니다.';
};

document.getElementById('qfPrism').onclick = () => {
  filterMode = 'prism';
  setActiveQuickButton('qfPrism');
  applyFilterPresetValues(1.8, 0.3, 2.0, 1.8);
  statusEl.textContent = '[프리즘 색수차] 적·청 파장을 극대화하여 렌즈 코팅 반사를 강조합니다.';
};

const onManualRgbSlide = () => {
  filterMode = 'manual';
  setActiveQuickButton(null);
  rebuildColorLUT();
};
rGainSlider.oninput = onManualRgbSlide;
gGainSlider.oninput = onManualRgbSlide;
bGainSlider.oninput = onManualRgbSlide;
contrastSlider.oninput = onManualRgbSlide;

function extract32x32Patch(origX, origY) {
  const vw = video.videoWidth || 1280, vh = video.videoHeight || 720;
  const sx = Math.max(0, Math.min(vw - 32, Math.round(origX - 16)));
  const sy = Math.max(0, Math.min(vh - 32, Math.round(origY - 16)));
  cnnCtx.drawImage(video, sx, sy, 32, 32, 0, 0, 32, 32);
  const data = cnnCtx.getImageData(0, 0, 32, 32).data;
  const out = new Float32Array(32 * 32 * 3);
  for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
    const adj = applyRgbToPixel(data[i], data[i + 1], data[i + 2]);
    out[j] = adj[0] / 255; out[j + 1] = adj[1] / 255; out[j + 2] = adj[2] / 255;
  }
  return out;
}

function captureTargetThumbnail(origX, origY, meta = {}) {
  try {
    const vw = video.videoWidth || 1280, vh = video.videoHeight || 720, cropSize = 64;
    const sx = Math.max(0, Math.min(vw - cropSize, Math.round(origX - cropSize / 2)));
    const sy = Math.max(0, Math.min(vh - cropSize, Math.round(origY - cropSize / 2)));
    thumbCtx.drawImage(video, sx, sy, cropSize, cropSize, 0, 0, 64, 64);
    const imgData = thumbCtx.getImageData(0, 0, 64, 64);
    const d = imgData.data;
    for (let i = 0; i < d.length; i += 4) {
      const adj = applyRgbToPixel(d[i], d[i + 1], d[i + 2]);
      d[i] = adj[0]; d[i + 1] = adj[1]; d[i + 2] = adj[2];
    }
    thumbCtx.putImageData(imgData, 0, 0);
    thumbCtx.strokeStyle = 'rgba(56, 189, 248, 0.85)'; thumbCtx.lineWidth = 1.5;
    thumbCtx.beginPath(); thumbCtx.arc(32, 32, 10, 0, Math.PI * 2); thumbCtx.stroke();
    const stamp = 'L:' + (meta.lux ?? currentLux) + ' R' + rgbState.r.toFixed(1) + 'G' + rgbState.g.toFixed(1) + 'B' + rgbState.b.toFixed(1);
    thumbCtx.fillStyle = 'rgba(0, 0, 0, 0.72)';
    thumbCtx.fillRect(0, 52, 64, 12);
    thumbCtx.fillStyle = '#fde047';
    thumbCtx.font = 'bold 8px monospace';
    thumbCtx.textAlign = 'center';
    thumbCtx.fillText(stamp, 32, 61);
    return thumbCanvas.toDataURL('image/jpeg', 0.72);
  } catch (e) { return ''; }
}

LensAI.trackAndFetchVisitors().then((count) => {
  if (typeof count === 'number') { currentVisitorCount = count; visitorCountText.textContent = count.toLocaleString('ko-KR'); }
});

function updateAiStatUI() {
  const c = LensAI.getCounts();
  aiSampleStat.textContent = 'AI 메모리: 렌즈 ' + c.pos + ' / 오탐 ' + c.neg + ' | 조도학습: ' + c.luxCount + '건';
}

function setAdminSubMode(mode) {
  adminSubMode = mode;
  tabTrainBtn.classList.remove('selected'); tabReviewBtn.classList.remove('selected');
  tabRgbBtn.classList.remove('selected'); tabServerBtn.classList.remove('selected');
  trainModeBox.style.display = 'none'; reviewModeBox.style.display = 'none';
  rgbModeBox.style.display = 'none'; serverModeBox.style.display = 'none';

  if (mode === 'train') {
    tabTrainBtn.classList.add('selected'); trainModeBox.style.display = 'block';
    statusEl.textContent = '[학습 모드] 렌즈 터치(피크+조도+RGB 자동캡처) 후 [+렌즈 샘플] -> [AI 학습/배포]';
  } else if (mode === 'review') {
    tabReviewBtn.classList.add('selected'); reviewModeBox.style.display = 'block';
    manualPin = null; LensAI.fetchPendingQueue().then(() => updateAiStatUI());
    statusEl.textContent = '[검토 모드] 썸네일 터치 확대 후 조도·RGB 데이터와 함께 승인하세요.';
  } else if (mode === 'rgb') {
    tabRgbBtn.classList.add('selected'); rgbModeBox.style.display = 'block';
    statusEl.textContent = '[RGB 미세조정] 슬라이더를 직접 움직여 조도별 최적 색감을 찾으세요.';
  } else {
    tabServerBtn.classList.add('selected'); serverModeBox.style.display = 'block';
    backendUrlInput.value = backendUrl;
    statusEl.textContent = '[서버 연동] 외부 분석 API 주소 및 가상 IR/RF 센서 테스트를 제어합니다.';
  }
}

function applyAdminUIState() {
  if (isAdminMode) {
    adminEntryBtn.textContent = '관리자 종료'; adminEntryBtn.classList.add('active'); adminPanel.classList.add('visible');
    setAdminSubMode(adminSubMode); LensAI.fetchPendingQueue().then(() => updateAiStatUI());
  } else {
    adminEntryBtn.textContent = '관리자 모드'; adminEntryBtn.classList.remove('active'); adminPanel.classList.remove('visible');
    manualPin = null;
  }
}

adminEntryBtn.addEventListener('click', () => {
  if (isAdminMode) {
    isAdminMode = false; localStorage.removeItem('lens_ai_is_admin'); applyAdminUIState();
    statusEl.textContent = '일반 사용자 모드로 전환되었습니다.';
  } else {
    const pw = prompt('관리자 비밀번호를 입력하세요:');
    if (pw === ADMIN_PASSCODE) { isAdminMode = true; localStorage.setItem('lens_ai_is_admin', 'true'); uiPanel.classList.remove('collapsed'); applyAdminUIState(); }
    else if (pw !== null) alert('비밀번호가 일치하지 않습니다.');
  }
});

tabTrainBtn.onclick = () => setAdminSubMode('train');
tabReviewBtn.onclick = () => setAdminSubMode('review');
tabRgbBtn.onclick = () => setAdminSubMode('rgb');
tabServerBtn.onclick = () => setAdminSubMode('server');

backendUrlInput.oninput = () => {
  backendUrl = backendUrlInput.value.trim();
  localStorage.setItem('lens_ai_backend_url', backendUrl);
};

const testServerBtn = document.getElementById('testServerBtn');
if (testServerBtn) {
  testServerBtn.onclick = async () => {
    const targetUrl = backendUrlInput.value.trim() || DEFAULT_BACKEND_URL;
    backendUrl = targetUrl;
    localStorage.setItem('lens_ai_backend_url', backendUrl);
    statusEl.textContent = 'Render 서버로 테스트 신호 전송 중... (수면 모드 시 최대 50초 소요)';
    try {
      const res = await fetch(backendUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          version: APP_VERSION,
          confidence: 85,
          position: { x: 640, y: 360 },
          meta: { irSensor: mockIrActive, rfSensor: mockRfActive, test: true },
          timestamp: Date.now()
        })
      });
      if (res.ok) {
        const data = await res.json();
        statusEl.textContent = '✅ 서버 연결 성공! 위험도: ' + data.risk_level + ' (' + data.final_confidence + '%) | 모드: ' + data.model_mode;
      } else {
        statusEl.textContent = '❌ 서버 응답 오류: HTTP ' + res.status;
      }
    } catch (e) {
      statusEl.textContent = '❌ 서버 연결 실패: 주소 또는 인터넷 상태를 확인하세요.';
    }
  };
}

mockIrBtn.onclick = () => {
  mockIrActive = !mockIrActive;
  mockIrBtn.textContent = '가상 IR: ' + (mockIrActive ? 'ON' : 'OFF');
  mockIrBtn.classList.toggle('active', mockIrActive);
  statusEl.textContent = mockIrActive ? '[테스트] 가상 적외선(IR) 반사 신호 주입 활성화됨' : '[테스트] 가상 IR 반사 신호 해제됨';
};

mockRfBtn.onclick = () => {
  mockRfActive = !mockRfActive;
  mockRfBtn.textContent = '가상 RF: ' + (mockRfActive ? 'ON' : 'OFF');
  mockRfBtn.classList.toggle('active', mockRfActive);
  statusEl.textContent = mockRfActive ? '[테스트] 가상 무선 주파수(RF) 감지 가중치 활성화됨' : '[테스트] 가상 RF 감지 해제됨';
};

applyAdminUIState();

setTimeout(() => {
  LensAI.loadFromCloudAndInit().then(async () => {
    if (isAdminMode) await LensAI.fetchPendingQueue();
    updateAiStatUI();
    if (filterMode === 'auto') applyAutoLuxPreset(true);
  }).catch(() => {});
}, 200);

function mapScreenToVideo(clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const vw = video.videoWidth || 1280, vh = video.videoHeight || 720;
  const screenW = rect.width || window.innerWidth, screenH = rect.height || window.innerHeight;
  const videoRatio = vw / vh, screenRatio = screenW / screenH;
  let visibleW = vw, visibleH = vh, offsetX = 0, offsetY = 0;
  if (videoRatio > screenRatio) { visibleW = vh * screenRatio; offsetX = (vw - visibleW) / 2; }
  else { visibleH = vw / screenRatio; offsetY = (vh - visibleH) / 2; }
  const normX = Math.max(0, Math.min(1, (clientX - rect.left) / screenW));
  const normY = Math.max(0, Math.min(1, (clientY - rect.top) / screenH));
  return { x: Math.round(offsetX + normX * visibleW), y: Math.round(offsetY + normY * visibleH) };
}

function captureCurrentEnvMeta() {
  return {
    lux: currentLux,
    flashMode: flashMode,
    rgb: { r: rgbState.r, g: rgbState.g, b: rgbState.b, contrast: rgbState.contrast }
  };
}

canvas.addEventListener('pointerdown', (e) => {
  if (!isAdminMode || adminSubMode !== 'train') return;
  if (!isRunning) { statusEl.textContent = '먼저 [카메라 시작]을 누른 뒤 렌즈 위치를 터치하세요.'; return; }
  const pt = mapScreenToVideo(e.clientX, e.clientY);
  manualPin = { x: pt.x, y: pt.y, time: performance.now() };
  peakPinPatch = extract32x32Patch(pt.x, pt.y);
  peakPinScore = -1;
  peakPinMeta = captureCurrentEnvMeta();
  statusEl.textContent = '위치 지정됨! 피크 반사+조도+RGB 추적 중... [+렌즈 샘플]을 누르세요.';
});

document.getElementById('addPosBtn').onclick = () => {
  if (!isAdminMode) return;
  if (manualPin && isRunning) {
    const bestPatch = peakPinPatch || extract32x32Patch(manualPin.x, manualPin.y);
    const bestMeta = peakPinMeta || captureCurrentEnvMeta();
    LensAI.addSample(bestPatch, true, bestMeta);
    manualPin = null; peakPinPatch = null; peakPinScore = -1; peakPinMeta = null; updateAiStatUI();
    statusEl.textContent = '피크 반사 + 조도(' + bestMeta.lux + ') + RGB(' + bestMeta.rgb.r + '/' + bestMeta.rgb.g + '/' + bestMeta.rgb.b + ') 학습 등록 완료!';
    return;
  }
  if (latestCandidateItems.length === 0) { statusEl.textContent = '먼저 화면에서 카메라 렌즈 위치를 손가락으로 터치해 지정하세요.'; return; }
  const topCand = latestCandidateItems.at(0);
  LensAI.addSample(topCand.patch, true, topCand.meta);
  updateAiStatUI(); statusEl.textContent = '자동 후보 1순위의 렌즈 및 조도·RGB 데이터가 저장되었습니다.';
};

document.getElementById('addNegBtn').onclick = () => {
  if (!isAdminMode) return;
  if (manualPin && isRunning) {
    const bestPatch = peakPinPatch || extract32x32Patch(manualPin.x, manualPin.y);
    LensAI.addSample(bestPatch, false);
    manualPin = null; peakPinPatch = null; peakPinScore = -1; peakPinMeta = null; updateAiStatUI();
    statusEl.textContent = '터치 위치의 오탐 패턴이 [오탐 샘플(+1)]로 저장되었습니다!';
    return;
  }
  if (latestCandidateItems.length === 0) { statusEl.textContent = '오탐으로 지정할 위치를 화면에서 터치하거나 오탐 발생 시 누르세요.'; return; }
  LensAI.addSample(latestCandidateItems.at(0).patch, false);
  updateAiStatUI(); statusEl.textContent = '현재 오탐 후보 1순위가 [오탐 샘플(+1)]로 저장되었습니다.';
};

trainAiBtn.onclick = async () => {
  if (!isAdminMode) return;
  const c = LensAI.getCounts();
  if (c.pos + c.neg < 1) { statusEl.textContent = '최소 1개 이상의 렌즈 또는 오탐 샘플을 먼저 추가해 주세요.'; return; }
  statusEl.textContent = 'AI 핀셋 메모리 및 조도별 최적 RGB 모델 배포 중...';
  await LensAI.trainWithUserSamples();
  const ok = await LensAI.publishSamplesToCloud();
  manualPin = null; peakPinPatch = null; peakPinMeta = null; updateAiStatUI();
  statusEl.textContent = ok ? 'AI 학습 및 클라우드 배포 완료! (렌즈:' + c.pos + ' / 조도데이터:' + c.luxCount + '건)' : '로컬 저장 완료 (Firebase 전송 실패)';
};

function formatRgbMetaText(meta) {
  if (!meta || !meta.rgb) return 'RGB: 기본(1.0/1.0/1.0)';
  return 'RGB: ' + meta.rgb.r + ' / ' + meta.rgb.g + ' / ' + meta.rgb.b + ' (C:' + meta.rgb.contrast + ')';
}

function openZoomPreview(item) {
  if (!item.thumb || !item.thumb.startsWith('data:image')) return;
  zoomImg.src = item.thumb;
  const luxText = (item.meta && typeof item.meta.lux === 'number') ? item.meta.lux + ' (' + getLuxCategory(item.meta.lux) + ')' : '미기록';
  zoomMeta.innerHTML = '조도 수치: <b>' + luxText + '</b> | OS: <b>' + item.os + '</b><br>' +
    '적용 필터: <b>' + formatRgbMetaText(item.meta) + '</b><br>' +
    '반사 급등: <b>' + (item.meta.netSpike || 0) + '</b> | 프리즘: <b>' + (item.meta.prismShift || 0) + '%</b>';
  zoomModal.classList.add('open');
}

document.getElementById('closeZoomBtn').onclick = () => { zoomModal.classList.remove('open'); };
zoomModal.addEventListener('click', (e) => { if (e.target === zoomModal) zoomModal.classList.remove('open'); });

async function renderPendingModal() {
  pendingListEl.innerHTML = '<div style="padding:20px; color:#a1a1aa;">대기 데이터 불러오는 중...</div>';
  const list = await LensAI.fetchPendingQueue();
  updateAiStatUI();
  if (list.length === 0) { pendingListEl.innerHTML = '<div style="padding:20px; color:#a1a1aa;">현재 검토 대기 중인 데이터가 없습니다.</div>'; return; }

  pendingListEl.innerHTML = '';
  for (const item of list) {
    const isUserData = item.sender !== 'admin';
    const div = document.createElement('div');
    div.className = 'pending-item' + (isUserData ? ' user-submitted' : '');

    const thumbDiv = document.createElement('div');
    thumbDiv.className = 'thumb-box';
    if (item.thumb && item.thumb.startsWith('data:image')) {
      const img = document.createElement('img'); img.src = item.thumb; img.alt = '타겟 썸네일';
      thumbDiv.appendChild(img); thumbDiv.onclick = () => openZoomPreview(item);
    } else { thumbDiv.textContent = '이미지없음'; }

    const senderHtml = isUserData ? '<span class="source-badge-user">일반 사용자</span>' : '<span class="source-badge-admin">관리자</span>';
    const luxValStr = (item.meta && typeof item.meta.lux === 'number') ? '조도:' + item.meta.lux : '조도:-';
    const infoDiv = document.createElement('div');
    infoDiv.className = 'pending-info';
    infoDiv.innerHTML = senderHtml + '<b>(' + item.os + ') ' + luxValStr + '</b><br>' + formatRgbMetaText(item.meta) + '<br>급등:' + (item.meta.netSpike || 0) + ' | 프리즘:' + (item.meta.prismShift || 0) + '%';

    const actDiv = document.createElement('div'); actDiv.className = 'pending-actions';
    const posAppBtn = document.createElement('button'); posAppBtn.className = 'btn-approve-pos'; posAppBtn.textContent = '렌즈 승인';
    posAppBtn.onclick = async () => {
      LensAI.addSample(item.p32, true, item.meta); await LensAI.removePendingItem(item.id);
      await LensAI.trainWithUserSamples(); await LensAI.publishSamplesToCloud(); renderPendingModal();
    };

    const negAppBtn = document.createElement('button'); negAppBtn.className = 'btn-approve-neg'; negAppBtn.textContent = '오탐 승인';
    negAppBtn.onclick = async () => {
      LensAI.addSample(item.p32, false); await LensAI.removePendingItem(item.id);
      await LensAI.trainWithUserSamples(); await LensAI.publishSamplesToCloud(); renderPendingModal();
    };

    const rejBtn = document.createElement('button'); rejBtn.className = 'btn-reject'; rejBtn.textContent = '삭제';
    rejBtn.onclick = async () => { await LensAI.removePendingItem(item.id); renderPendingModal(); };

    actDiv.appendChild(posAppBtn); actDiv.appendChild(negAppBtn); actDiv.appendChild(rejBtn);
    div.appendChild(thumbDiv); div.appendChild(infoDiv); div.appendChild(actDiv);
    pendingListEl.appendChild(div);
  }
}

openReviewBtn.onclick = () => { if (!isAdminMode) return; adminModal.classList.add('open'); renderPendingModal(); };
document.getElementById('closeModalBtn').onclick = () => { adminModal.classList.remove('open'); };
document.getElementById('approveAllBtn').onclick = async () => {
  const list = LensAI.getPendingList().slice(); if (list.length === 0) return;
  for (const item of list) { LensAI.addSample(item.p32, true, item.meta); await LensAI.removePendingItem(item.id); }
  await LensAI.trainWithUserSamples(); await LensAI.publishSamplesToCloud(); renderPendingModal();
  statusEl.textContent = '대기 데이터(조도·RGB 포함) 전체 학습 및 배포 완료!';
};
document.getElementById('resetModelBtn').onclick = async () => {
  if (!confirm('AI 메모리와 조도-RGB 학습 데이터를 모두 초기화할까요?')) return;
  await LensAI.resetAll(); updateAiStatUI(); adminModal.classList.remove('open');
  statusEl.textContent = 'AI 메모리 및 조도 학습 데이터가 초기화되었습니다.';
};

function pad2(n) { return String(n).padStart(2, '0'); }
function getFormattedNow() {
  const d = new Date();
  return d.getFullYear() + '-' + pad2(d.getMonth() + 1) + '-' + pad2(d.getDate()) + ' ' + pad2(d.getHours()) + ':' + pad2(d.getMinutes()) + ':' + pad2(d.getSeconds());
}
function updateClocks() {
  clockOverlay.textContent = getFormattedNow();
  if (isRecording) {
    const totalSec = Math.floor((performance.now() - recStartTime) / 1000);
    recElapsedText = pad2(Math.floor(totalSec / 60)) + ':' + pad2(totalSec % 60);
    recTimerBadge.textContent = '● REC ' + recElapsedText;
  }
}
updateClocks(); setInterval(updateClocks, 250);

function updateIntervalUI() {
  const ms = Number(intervalInput.value), hz = (1000 / ms).toFixed(1).replace(/\.0$/, '');
  if (flashMode === 'flicker') intLabel.innerHTML = '플리커 점멸 속도: <b id="intVal">' + ms + 'ms (' + hz + 'Hz)</b>';
  else if (flashMode === 'off') intLabel.innerHTML = '야간 적외선(IR): <b id="intVal">플래시 꺼짐 (감지중)</b>';
  else intLabel.innerHTML = isIOS ? '점진 펄스(iOS): <b id="intVal">상시 점등(ON)</b>' : '점진 펄스 강도변화: <b id="intVal">' + ms + 'ms</b>';
}
updateIntervalUI();

drawerHandle.addEventListener('touchstart', (e) => { touchStartY = e.touches.item(0).clientY; }, { passive: true });
drawerHandle.addEventListener('touchend', (e) => {
  const deltaY = e.changedTouches.item(0).clientY - touchStartY;
  if (deltaY > 20) uiPanel.classList.add('collapsed');
  else if (deltaY < -20) uiPanel.classList.remove('collapsed');
  else uiPanel.classList.toggle('collapsed');
});
drawerHandle.addEventListener('click', () => { uiPanel.classList.toggle('collapsed'); });

expSlider.oninput = async () => { document.getElementById('expVal').textContent = expSlider.value + ' EV'; await applyLowExposure(); };
minConfInput.oninput = () => { document.getElementById('confVal').textContent = minConfInput.value + '%'; };
intervalInput.oninput = () => { updateIntervalUI(); if (isRunning) startFlashController(); };

flashModeBtn.onclick = () => {
  flashModeBtn.classList.remove('ramp', 'off');
  if (flashMode === 'ramp') {
    flashMode = 'flicker';
    flashModeBtn.textContent = '플래시: 플리커';
  } else if (flashMode === 'flicker') {
    flashMode = 'off';
    flashModeBtn.textContent = '플래시: 사용 안함(IR)';
    flashModeBtn.classList.add('off');
  } else {
    flashMode = 'ramp';
    flashModeBtn.textContent = '플래시: 점진 펄스';
    flashModeBtn.classList.add('ramp');
  }
  updateIntervalUI();
  if (filterMode === 'auto') applyAutoLuxPreset(true);
  if (isRunning) startFlashController();
};

recBtn.onclick = () => {
  if (!isRunning) { statusEl.textContent = '먼저 [카메라 시작] 버튼을 눌러주세요.'; return; }
  if (isRecording) stopRecording(); else startRecording();
};

function fallbackDownload(blob, fileName) {
  const url = URL.createObjectURL(blob), a = document.createElement('a');
  a.href = url; a.download = fileName; document.body.appendChild(a); a.click(); document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}

function startRecording() {
  if (typeof MediaRecorder === 'undefined') { statusEl.textContent = '현재 브라우저에서 영상 녹화를 지원하지 않습니다.'; return; }
  try {
    recCanvas.width = video.videoWidth || 1280; recCanvas.height = video.videoHeight || 720;
    const canvasStream = recCanvas.captureStream(30); recordedChunks = new Array();
    let mimeType = '';
    if (MediaRecorder.isTypeSupported('video/mp4')) mimeType = 'video/mp4';
    else if (MediaRecorder.isTypeSupported('video/webm;codecs=vp9')) mimeType = 'video/webm;codecs=vp9';
    else if (MediaRecorder.isTypeSupported('video/webm')) mimeType = 'video/webm';
    mediaRecorder = mimeType ? new MediaRecorder(canvasStream, { mimeType }) : new MediaRecorder(canvasStream);
    mediaRecorder.ondataavailable = (e) => { if (e.data && e.data.size > 0) recordedChunks.push(e.data); };
    mediaRecorder.onstop = async () => {
      const blobType = mimeType || 'video/mp4', ext = blobType.includes('webm') ? 'webm' : 'mp4';
      const nowStr = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      const fileName = 'glasses-detect-' + nowStr + '.' + ext;
      const blob = new Blob(recordedChunks, { type: blobType }), file = new File(new Array(blob), fileName, { type: blobType });
      if (navigator.canShare && navigator.canShare({ files: new Array(file) })) {
        try { await navigator.share({ files: new Array(file), title: 'AI 불법 카메라 검출 영상' }); statusEl.textContent = '공유 창에서 [비디오 저장]을 누르면 사진첩에 저장됩니다.'; return; }
        catch (err) { if (err.name === 'AbortError') { statusEl.textContent = '공유가 취소되었습니다.'; return; } }
      }
      fallbackDownload(blob, fileName); statusEl.textContent = '녹화 영상이 다운로드 폴더에 저장되었습니다.';
    };
    mediaRecorder.start(200); isRecording = true; recStartTime = performance.now(); recElapsedText = '00:00';
    recTimerBadge.textContent = '● REC 00:00'; recTimerBadge.classList.add('active');
    recBtn.classList.add('recording'); recLabel.textContent = 'STOP';
    statusEl.textContent = '녹화 중(조도·RGB 필터 기록중)... 다시 누르면 저장됩니다.';
  } catch (err) { statusEl.textContent = '녹화 오류: ' + err.message; }
}

function stopRecording() {
  if (!isRecording) return;
  isRecording = false; recTimerBadge.classList.remove('active');
  recBtn.classList.remove('recording'); recLabel.textContent = 'REC';
  if (mediaRecorder && mediaRecorder.state !== 'inactive') mediaRecorder.stop();
}

toggleBtn.onclick = async () => { if (isRunning) stopCamera(); else await startCamera(); };

async function getRearCameraWithTorch() {
  const initialStream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } }, audio: false
  });
  const initialTrack = initialStream.getVideoTracks().at(0);
  const caps = initialTrack.getCapabilities ? initialTrack.getCapabilities() : {};
  if (caps.torch) return initialStream;
  const devices = await navigator.mediaDevices.enumerateDevices(), videoDevices = devices.filter(d => d.kind === 'videoinput');
  for (const dev of videoDevices) {
    if (dev.deviceId === initialTrack.getSettings().deviceId) continue;
    const label = (dev.label || '').toLowerCase();
    if (label.includes('front') || label.includes('전면')) continue;
    try {
      const testStream = await navigator.mediaDevices.getUserMedia({
        video: { deviceId: { exact: dev.deviceId }, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } }, audio: false
      });
      const testTrack = testStream.getVideoTracks().at(0);
      const testCaps = testTrack.getCapabilities ? testTrack.getCapabilities() : {};
      if (testCaps.torch) { initialStream.getTracks().forEach(t => t.stop()); return testStream; }
      testStream.getTracks().forEach(t => t.stop());
    } catch (e) {}
  }
  return initialStream;
}

async function startCamera() {
  try {
    stream = await getRearCameraWithTorch(); video.srcObject = stream; await video.play();
    track = stream.getVideoTracks().at(0);
    const caps = track.getCapabilities ? track.getCapabilities() : {};
    torchSupported = Boolean(caps.torch);
    isRunning = true; offBaseline = null; offRgbBuf = null; temporalAvg = null; lastTargets = new Array(); trackHistory = new Array(); manualPin = null; peakPinPatch = null;
    toggleBtn.textContent = '카메라 멈춤'; toggleBtn.classList.add('running');
    await new Promise(r => setTimeout(r, 200)); await applyLowExposure();
    if (torchSupported) startFlashController();
    else { isConstantTorchMode = true; statusEl.textContent = '플래시 미지원 렌즈로 감지됨 (광학 필터 + 야간 IR 모드 작동 중)'; }
    animFrameId = requestAnimationFrame(processFrame);
  } catch (err) { statusEl.textContent = '카메라 접근 실패: HTTPS 및 권한을 확인하세요.'; }
}

function stopCamera() {
  if (isRecording) stopRecording();
  isRunning = false; isConstantTorchMode = false;
  if (strobeTimer) { clearTimeout(strobeTimer); strobeTimer = null; }
  if (animFrameId) { cancelAnimationFrame(animFrameId); animFrameId = null; }
  if (track) { try { track.applyConstraints({ advanced: new Array({ torch: false }) }); } catch (e) {} track.stop(); track = null; }
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  video.srcObject = null; torchOn = false; offBaseline = null; offRgbBuf = null; temporalAvg = null;
  currGray = null; lastTargets = new Array(); latestCandidateItems = new Array(); trackHistory = new Array(); manualPin = null; peakPinPatch = null;
  renderCtx.clearRect(0, 0, renderCanvas.width, renderCanvas.height);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  toggleBtn.textContent = '카메라 시작'; toggleBtn.classList.remove('running');
  statusEl.textContent = '카메라가 정지되었습니다.';
}

async function applyLowExposure() {
  if (!track || !track.getCapabilities || isBusyApplying) return;
  isBusyApplying = true;
  try {
    const caps = track.getCapabilities(), baseEv = Number(expSlider.value), advanced = new Array();
    if (caps.exposureCompensation) {
      const targetEv = Math.max(caps.exposureCompensation.min, Math.min(caps.exposureCompensation.max, baseEv));
      advanced.push({ exposureCompensation: targetEv });
    }
    if (caps.exposureMode && caps.exposureMode.includes('manual') && caps.exposureTime) {
      const ratio = Math.max(0, Math.min(1, (baseEv + 3) / 3));
      const minTime = caps.exposureTime.min, maxTime = Math.min(caps.exposureTime.max, 250);
      advanced.push({ exposureMode: 'manual', exposureTime: minTime + (maxTime - minTime) * Math.max(0.015, ratio * 0.35) });
    }
    if (advanced.length > 0) await track.applyConstraints({ advanced });
  } catch (e) {}
  isBusyApplying = false;
}

async function setTorchState(on, strength = 1.0) {
  if (!track || !torchSupported || isBusyApplying) return;
  isBusyApplying = true;
  try {
    const constraint = { torch: on };
    if (on && strength < 1.0) constraint.torchStrength = strength;
    await track.applyConstraints({ advanced: new Array(constraint) });
    torchOn = on; torchChangeTime = performance.now();
  } catch (e) {
    try { await track.applyConstraints({ advanced: new Array({ torch: on }) }); torchOn = on; torchChangeTime = performance.now(); } catch (err) {}
  }
  isBusyApplying = false;
}

function startFlashController() {
  if (strobeTimer) clearTimeout(strobeTimer);
  pulseStep = 0;
  if (!isRunning || !track) return;

  if (flashMode === 'off') {
    isConstantTorchMode = true; offBaseline = null; offRgbBuf = null;
    if (torchSupported) setTorchState(false, 1.0);
    statusEl.textContent = isAdminMode
      ? '[야간 IR 모드] 플래시 OFF 상태입니다. 적외선 점을 터치 후 학습하세요.'
      : '야간 적외선(IR) 검출 모드 작동 중... 어두운 곳을 비추세요.';
    return;
  }

  if (!torchSupported) return;
  if (flashMode === 'flicker') {
    isConstantTorchMode = false; offBaseline = null; offRgbBuf = null;
    statusEl.textContent = isAdminMode
      ? '[플리커] 렌즈 터치 후 [+렌즈 샘플] -> [AI 학습/배포]를 누르세요.'
      : '플리커 + 프리즘 색감 파동 검출 작동 중...';
    const flickerTick = async () => {
      if (!isRunning || !track || flashMode !== 'flicker') return;
      const intervalMs = Math.max(80, Number(intervalInput.value));
      await setTorchState(!torchOn, 1.0);
      if (isRunning && flashMode === 'flicker') strobeTimer = setTimeout(flickerTick, intervalMs);
    };
    strobeTimer = setTimeout(flickerTick, 60);
    return;
  }
  if (isIOS) {
    isConstantTorchMode = true; offBaseline = null; offRgbBuf = null; setTorchState(true, 1.0);
    statusEl.textContent = isAdminMode
      ? '[점진 펄스 iOS] 렌즈 터치 후 [+렌즈 샘플] -> [AI 학습/배포]를 누르세요.'
      : '점진 펄스(iOS) + 프리즘 색감 파동 검출 중...';
  } else {
    isConstantTorchMode = true; offBaseline = null; offRgbBuf = null;
    const waveLevels = [0.25, 0.45, 0.7, 1.0, 0.7, 0.45];
    statusEl.textContent = isAdminMode
      ? '[점진 펄스 Android] 렌즈 터치 후 [+렌즈 샘플] -> [AI 학습/배포]를 누르세요.'
      : '점진 펄스(Android) + 프리즘 색감 파동 검출 중...';
    const androidRampTick = async () => {
      if (!isRunning || !track || flashMode !== 'ramp' || isIOS) return;
      const stepMs = Math.max(80, Number(intervalInput.value)), level = waveLevels[pulseStep];
      pulseStep = (pulseStep + 1) % waveLevels.length;
      await setTorchState(true, level);
      if (isRunning && flashMode === 'ramp') strobeTimer = setTimeout(androidRampTick, stepMs);
    };
    setTorchState(true, 0.25).then(() => {
      if (isRunning && flashMode === 'ramp') {
        strobeTimer = setTimeout(androidRampTick, Math.max(80, Number(intervalInput.value)));
      }
    });
  }
}

function getGuideRect(vw, vh) {
  const screenW = window.innerWidth || vw, screenH = window.innerHeight || vh;
  const videoRatio = vw / vh, screenRatio = screenW / screenH;
  let visibleW = vw, visibleH = vh, offsetX = 0, offsetY = 0;
  if (videoRatio > screenRatio) { visibleW = vh * screenRatio; offsetX = (vw - visibleW) / 2; }
  else { visibleH = vw / screenRatio; offsetY = (vh - visibleH) / 2; }
  const uiRect = uiPanel.getBoundingClientRect();
  const visibleBottomRatio = Math.max(0.35, Math.min(1, uiRect.top / screenH));
  const boxW = Math.round(visibleW * 0.74), boxH = Math.round(visibleH * 0.30);
  const bx = Math.round(offsetX + (visibleW - boxW) / 2);
  const by = Math.max(Math.round(offsetY + 20), Math.round(offsetY + (visibleH * visibleBottomRatio - boxH) / 2));
  return { bx, by, boxW, boxH };
}

function getConfidenceStyle(conf) {
  const ratio = Math.max(0, Math.min(1, (conf - 45) / (80 - 45))), hue = Math.round(135 * (1 - ratio));
  return {
    stroke: 'hsl(' + hue + ', 92%, 50%)',
    badgeBg: 'hsla(' + hue + ', 92%, 48%, 0.94)',
    textColor: conf >= 72 ? '#ffffff' : '#000000'
  };
}

function drawOverlay(w, h, guide, targets) {
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(255, 214, 10, 0.85)'; ctx.lineWidth = 3;
  ctx.setLineDash([12, 8]); ctx.strokeRect(guide.bx, guide.by, guide.boxW, guide.boxH);
  ctx.setLineDash([]);

  if (isAdminMode && adminSubMode === 'train' && manualPin) {
    ctx.save(); ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 3.5;
    ctx.beginPath(); ctx.arc(manualPin.x, manualPin.y, 24, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([4, 4]); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(manualPin.x, manualPin.y, 13, 0, Math.PI * 2); ctx.stroke();
    ctx.setLineDash([]);
    const pinLabel = '피크 추적중'; ctx.font = 'bold 13px -apple-system, sans-serif';
    const ptw = ctx.measureText(pinLabel).width;
    const plx = Math.min(Math.max(manualPin.x - ptw / 2 - 6, 8), w - ptw - 20);
    const ply = manualPin.y > 60 ? manualPin.y - 30 : manualPin.y + 40;
    ctx.fillStyle = 'rgba(2, 132, 199, 0.95)'; ctx.fillRect(plx, ply - 15, ptw + 12, 20);
    ctx.fillStyle = '#ffffff'; ctx.fillText(pinLabel, plx + 6, ply); ctx.restore();
  }

  for (const t of targets) {
    const style = getConfidenceStyle(t.conf);
    ctx.strokeStyle = style.stroke; ctx.lineWidth = 4;
    ctx.beginPath(); ctx.arc(t.x, t.y, 20, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(t.x - 28, t.y); ctx.lineTo(t.x + 28, t.y);
    ctx.moveTo(t.x, t.y - 28); ctx.lineTo(t.x, t.y + 28); ctx.stroke();
    const label = (t.label || 'AI') + ' ' + t.conf + '%';
    ctx.font = 'bold 15px -apple-system, sans-serif';
    const tw = ctx.measureText(label).width;
    const lx = Math.min(Math.max(t.x - tw / 2 - 6, 8), w - tw - 20);
    const ly = t.y > 55 ? t.y - 28 : t.y + 36;
    ctx.fillStyle = style.badgeBg; ctx.fillRect(lx, ly - 17, tw + 12, 22);
    ctx.fillStyle = style.textColor; ctx.fillText(label, lx + 6, ly - 1);
  }
}

function drawRecordedMenuUI(vw, vh) {
  const isCollapsed = uiPanel.classList.contains('collapsed');
  const padX = Math.round(vw * 0.04), panelW = vw - padX * 2;
  const btnH = Math.round(vh * 0.068), gap = Math.round(vw * 0.025);
  const panelH = isCollapsed ? btnH + Math.round(vh * 0.045) : Math.round(vh * 0.28);
  const panelX = padX, panelY = vh - panelH - Math.round(vh * 0.02);

  recCtx.save();
  const topY = Math.round(vh * 0.022), leftX = Math.round(vw * 0.035);
  const verFont = Math.max(13, Math.round(vw * 0.027));
  recCtx.font = '800 ' + verFont + 'px -apple-system, sans-serif';
  const verW = recCtx.measureText(APP_VERSION).width + 22, verH = Math.round(verFont * 1.85);
  recCtx.fillStyle = 'rgba(15, 15, 18, 0.78)';
  recCtx.beginPath(); recCtx.roundRect(leftX, topY, verW, verH, 999); recCtx.fill();
  recCtx.fillStyle = '#34c759'; recCtx.textAlign = 'center'; recCtx.textBaseline = 'middle';
  recCtx.fillText(APP_VERSION, leftX + verW / 2, topY + verH / 2);

  const luxStr = '조도: ' + currentLux + ' (' + getLuxCategory(currentLux) + ')';
  const luxFont = Math.max(12, Math.round(vw * 0.024));
  recCtx.font = '800 ' + luxFont + 'px -apple-system, sans-serif';
  const luxW = recCtx.measureText(luxStr).width + 22, luxH = Math.round(luxFont * 1.8), luxY = topY + verH + 6;
  recCtx.fillStyle = 'rgba(15, 15, 18, 0.82)';
  recCtx.beginPath(); recCtx.roundRect(leftX, luxY, luxW, luxH, 999); recCtx.fill();
  recCtx.fillStyle = '#fde047'; recCtx.fillText(luxStr, leftX + luxW / 2, luxY + luxH / 2);

  const clockText = getFormattedNow(), clockFont = Math.max(14, Math.round(vw * 0.03));
  recCtx.font = 'bold ' + clockFont + 'px -apple-system, sans-serif';
  const clockW = recCtx.measureText(clockText).width + 32, clockH = Math.round(clockFont * 1.9);
  recCtx.fillStyle = 'rgba(15, 15, 18, 0.78)';
  recCtx.beginPath(); recCtx.roundRect((vw - clockW) / 2, topY, clockW, clockH, 999); recCtx.fill();
  recCtx.fillStyle = '#f4f4f5'; recCtx.fillText(clockText, vw / 2, topY + clockH / 2);

  const rgbStr = 'RGB: ' + rgbState.r.toFixed(1) + '/' + rgbState.g.toFixed(1) + '/' + rgbState.b.toFixed(1) + ' C:' + rgbState.contrast.toFixed(1);
  const rgbFont = Math.max(12, Math.round(vw * 0.023));
  recCtx.font = '800 ' + rgbFont + 'px -apple-system, sans-serif';
  const rgbW = recCtx.measureText(rgbStr).width + 24, rgbH = Math.round(rgbFont * 1.8), rgbY = topY + clockH + 6;
  recCtx.fillStyle = 'rgba(15, 15, 18, 0.82)';
  recCtx.beginPath(); recCtx.roundRect((vw - rgbW) / 2, rgbY, rgbW, rgbH, 999); recCtx.fill();
  recCtx.fillStyle = '#93c5fd'; recCtx.fillText(rgbStr, vw / 2, rgbY + rgbH / 2);

  const timerText = '● REC ' + recElapsedText, timerFont = Math.max(14, Math.round(vw * 0.03));
  recCtx.font = '800 ' + timerFont + 'px -apple-system, sans-serif';
  const timerW = recCtx.measureText(timerText).width + 30, timerH = Math.round(timerFont * 1.85);
  recCtx.fillStyle = 'rgba(255, 59, 48, 0.92)';
  recCtx.beginPath(); recCtx.roundRect((vw - timerW) / 2, panelY - timerH - 12, timerW, timerH, 999); recCtx.fill();
  recCtx.fillStyle = '#ffffff'; recCtx.fillText(timerText, vw / 2, panelY - timerH - 12 + timerH / 2);

  recCtx.fillStyle = 'rgba(15, 15, 18, 0.88)';
  recCtx.beginPath(); recCtx.roundRect(panelX, panelY, panelW, panelH, 20); recCtx.fill();
  recCtx.strokeStyle = 'rgba(255, 255, 255, 0.16)'; recCtx.lineWidth = 2; recCtx.stroke();

  const btnY = panelY + 22, singleBtnW = (panelW - gap * 3) / 2, fontSize = Math.max(14, Math.round(vw * 0.032));
  recCtx.fillStyle = '#ff3b30';
  recCtx.beginPath(); recCtx.roundRect(panelX + gap, btnY, singleBtnW, btnH, 12); recCtx.fill();
  recCtx.fillStyle = '#ffffff'; recCtx.font = 'bold ' + fontSize + 'px -apple-system, sans-serif';
  recCtx.fillText(toggleBtn.textContent, panelX + gap + singleBtnW / 2, btnY + btnH / 2);

  recCtx.fillStyle = flashMode === 'ramp' ? '#af52de' : (flashMode === 'off' ? '#2563eb' : '#ff9500');
  recCtx.beginPath(); recCtx.roundRect(panelX + gap * 2 + singleBtnW, btnY, singleBtnW, btnH, 12); recCtx.fill();
  recCtx.fillStyle = '#ffffff';
  recCtx.fillText(flashModeBtn.textContent, panelX + gap * 2 + singleBtnW * 1.5, btnY + btnH / 2);

  if (!isCollapsed) {
    const infoFont = Math.max(12, Math.round(vw * 0.025));
    recCtx.font = infoFont + 'px -apple-system, sans-serif';
    recCtx.textAlign = 'left';
    recCtx.fillStyle = '#e4e4e7';
    const rowStartY = btnY + btnH + Math.round(vh * 0.03);
    const rowGap = Math.round(vh * 0.036);
    recCtx.fillText('카메라 노출: ' + expSlider.value + ' EV | 필터: ' + filterMode.toUpperCase(), panelX + gap + 4, rowStartY);
    recCtx.fillText('AI 검출 기준: ' + minConfInput.value + '%', panelX + gap + 4, rowStartY + rowGap);
    recCtx.fillText(intLabel.textContent, panelX + gap + 4, rowStartY + rowGap * 2);
    recCtx.fillStyle = '#ffd60a';
    recCtx.textAlign = 'center';
    recCtx.fillText(statusEl.textContent, vw / 2, panelY + panelH - Math.round(vh * 0.022));
  }
  recCtx.restore();
}



function getLocalPrevMax(prevBuf, sw, x, y, r) {
  const up = (y - r) * sw, dn = (y + r) * sw, row = y * sw;
  return Math.max(
    prevBuf[row + x], prevBuf[up + x], prevBuf[dn + x],
    prevBuf[row + (x - r)], prevBuf[row + (x + r)],
    prevBuf[up + (x - r)], prevBuf[up + (x + r)],
    prevBuf[dn + (x - r)], prevBuf[dn + (x + r)]
  );
}

function computeSpatialPrismShift(data, sw, x, y) {
  const c4 = (y * sw + x) * 4;
  const cAdj = applyRgbToPixel(data[c4], data[c4 + 1], data[c4 + 2]);
  const cSum = Math.max(1, cAdj[0] + cAdj[1] + cAdj[2]);
  const cr = cAdj[0] / cSum, cg = cAdj[1] / cSum, cb = cAdj[2] / cSum;

  const offsets = [[0, -2], [0, 2], [-2, 0], [2, 0]];
  let rSum = 0, gSum = 0, bSum = 0;
  for (const o of offsets) {
    const p4 = ((y + o[1]) * sw + (x + o[0])) * 4;
    const adj = applyRgbToPixel(data[p4], data[p4 + 1], data[p4 + 2]);
    rSum += adj[0]; gSum += adj[1]; bSum += adj[2];
  }
  const rTot = Math.max(1, rSum + gSum + bSum);
  const rr = rSum / rTot, rg = gSum / rTot, rb = bSum / rTot;
  return Math.hypot(cr - rr, cg - rg, cb - rb);
}

let isOnnxBusy = false, lastOnnxTargets = [], lastOnnxTime = 0;
const onnxCapCanvas = document.createElement('canvas');
onnxCapCanvas.width = 640; onnxCapCanvas.height = 640;
const onnxCapCtx = onnxCapCanvas.getContext('2d');

async function syncDetectionWithBackend(payload) {
  if (!backendUrl || isOnnxBusy) return;
  isOnnxBusy = true;
  try {
    const res = await fetch(backendUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    if (res.ok) {
      const data = await res.json();
      if (Array.isArray(data.detections) && data.detections.length > 0 && payload.guideBox) {
        const g = payload.guideBox;
        lastOnnxTargets = data.detections.map(d => ({
          x: Math.round(g.bx + d.x * g.boxW),
          y: Math.round(g.by + d.y * g.boxH),
          conf: d.conf,
          label: 'ONNX'
        }));
        lastOnnxTime = performance.now();
        statusEl.textContent = '🎯 ONNX 검출: ' + data.onnx_confidence + '%';
      }
    }
  } catch (e) {}
  isOnnxBusy = false;
}

function processFrame(now) {
  if (!isRunning) return;
  animFrameId = requestAnimationFrame(processFrame);
  if (now - lastProcessTime < 16) return;
  lastProcessTime = now;
  if (video.readyState !== video.HAVE_ENOUGH_DATA) return;

  const vw = video.videoWidth, vh = video.videoHeight;
  if (canvas.width !== vw || canvas.height !== vh) { canvas.width = vw; canvas.height = vh; }

  if (filterMode === 'rgsweep') updateRgSweep(now);

  if (isAdminMode && adminSubMode === 'train' && manualPin && (now - manualPin.time < 1500)) {
    const curPatch = extract32x32Patch(manualPin.x, manualPin.y);
    const cIdx = (15 * 32 + 15) * 3;
    const centerBright = curPatch[cIdx] + curPatch[cIdx + 1] + curPatch[cIdx + 2];
    if (centerBright > peakPinScore) {
      peakPinScore = centerBright;
      peakPinPatch = curPatch;
      peakPinMeta = captureCurrentEnvMeta();
    }
  }

  const scale = 0.5, sw = Math.floor(vw * scale), sh = Math.floor(vh * scale);
  if (offCanvas.width !== sw || offCanvas.height !== sh) {
    offCanvas.width = sw; offCanvas.height = sh; offBaseline = null; offRgbBuf = null; temporalAvg = null;
    currGray = new Uint8Array(sw * sh);
  }

  offCtx.drawImage(video, 0, 0, sw, sh);
  const imgData = offCtx.getImageData(0, 0, sw, sh);
  const data = imgData.data, pixelCount = sw * sh;
  if (!currGray || currGray.length !== pixelCount) currGray = new Uint8Array(pixelCount);

  let rawLuxSum = 0, luxSamples = 0;
  const useCustomFilter = rgbState.isCustom;
  for (let i = 0, j = 0; j < pixelCount; i += 4, j++) {
    const r = data[i], g = data[i + 1], b = data[i + 2];
    if ((j & 15) === 0) {
      rawLuxSum += (0.299 * r + 0.587 * g + 0.114 * b);
      luxSamples++;
    }
    if (useCustomFilter) {
      const fr = lutR[r], fg = lutG[g], fb = lutB[b];
      currGray[j] = Math.max(fr, fg, fb);
    } else {
      currGray[j] = (r + g + b) / 3;
    }
  }
  updateLuxHUD(rawLuxSum / Math.max(1, luxSamples));
  if (filterMode === 'auto') applyAutoLuxPreset(false);

  if (rgbState.isCustom) {
    if (renderCanvas.width !== sw || renderCanvas.height !== sh) {
      renderCanvas.width = sw; renderCanvas.height = sh;
    }
    renderCanvas.style.display = 'block';
    const filteredImg = renderCtx.createImageData(sw, sh);
    const fData = filteredImg.data;
    for (let i = 0; i < data.length; i += 4) {
      fData[i] = lutR[data[i]];
      fData[i + 1] = lutG[data[i + 1]];
      fData[i + 2] = lutB[data[i + 2]];
      fData[i + 3] = 255;
    }
    renderCtx.putImageData(filteredImg, 0, 0);
  } else {
    renderCanvas.style.display = 'none';
  }

  if (!temporalAvg || temporalAvg.length !== pixelCount) { temporalAvg = new Uint8Array(pixelCount); temporalAvg.set(currGray); }

  const fullGuide = getGuideRect(vw, vh), elapsed = now - torchChangeTime;
  if (!isConstantTorchMode && !torchOn && elapsed > 30) {
    if (!offBaseline || offBaseline.length !== pixelCount) offBaseline = new Uint8Array(pixelCount);
    offBaseline.set(currGray);
  }
  const startX = Math.max(8, Math.floor(fullGuide.bx * scale)), endX = Math.min(sw - 8, Math.floor((fullGuide.bx + fullGuide.boxW) * scale));
  const startY = Math.max(8, Math.floor(fullGuide.by * scale)), endY = Math.min(sh - 8, Math.floor((fullGuide.by + fullGuide.boxH) * scale));
  const canDetect = isConstantTorchMode || (torchOn && elapsed > 30) || !torchSupported;

  if (canDetect) {
    const refBuf = (!isConstantTorchMode && offBaseline && offBaseline.length === pixelCount) ? offBaseline : temporalAvg;

    let globalDeltaSum = 0, motionDiffSum = 0, sampleCount = 0;
    for (let gy = startY; gy < endY; gy += 4) {
      const gRow = gy * sw;
      for (let gx = startX; gx < endX; gx += 4) {
        const diff = currGray[gRow + gx] - refBuf[gRow + gx];
        globalDeltaSum += Math.max(0, diff);
        motionDiffSum += Math.abs(diff);
        sampleCount++;
      }
    }
    const globalAvgShift = globalDeltaSum / Math.max(1, sampleCount);
    const avgMotionNoise = motionDiffSum / Math.max(1, sampleCount);

    if (avgMotionNoise <= 26) {
      const rawProposals = [];
      for (let y = startY; y < endY; y++) {
        const rowOffset = y * sw, u2 = (y - 2) * sw, d2 = (y + 2) * sw;
        for (let x = startX; x < endX; x++) {
          const idx = rowOffset + x, center = currGray[idx];
          if (center < 78) continue;

          const vAvg = (currGray[u2 + x] + currGray[d2 + x]) * 0.5, hAvg = (currGray[rowOffset + (x - 2)] + currGray[rowOffset + (x + 2)]) * 0.5;
          const vDiff = center - vAvg, hDiff = center - hAvg;
          if (vDiff < 14 || hDiff < 14) continue;

          const ringAvg = (vAvg + hAvg) * 0.5;
          if (ringAvg > 85 && center < 135) continue;

          const localPrevMax = getLocalPrevMax(refBuf, sw, x, y, 4);
          if (localPrevMax > 95) continue;
          const netSpike = (center - localPrevMax) - globalAvgShift;
          const minRequiredSpike = (flashMode === 'off') ? 10 : 15;
          if (netSpike < minRequiredSpike) continue;

          const prismShift = computeSpatialPrismShift(data, sw, x, y);
          if (flashMode !== 'off' && prismShift < 0.03) continue;

          rawProposals.push({
            x: Math.round(x / scale), y: Math.round(y / scale),
            score: (vDiff + hDiff) * 1.1 + netSpike * 1.8 + prismShift * 260,
            netSpike: Math.round(netSpike), prismShift: prismShift
          });
        }
      }
      rawProposals.sort((a, b) => b.score - a.score);
      const topProposals = [];
      for (const p of rawProposals) {
        if (!topProposals.some(t => Math.hypot(t.x - p.x, t.y - p.y) < 35)) topProposals.push(p);
        if (topProposals.length >= 6) break;
      }

      const aiCandidates = [], collectedItems = [], minThreshold = Number(minConfInput.value);
      const sensorBonus = (mockIrActive ? 0.08 : 0) + (mockRfActive ? 0.08 : 0);

      for (const prop of topProposals) {
        const patch32 = extract32x32Patch(prop.x, prop.y);
        const metaObj = {
          netSpike: prop.netSpike,
          prismShift: Math.round(prop.prismShift * 100),
          lux: currentLux,
          flashMode: flashMode,
          irSensor: mockIrActive,
          rfSensor: mockRfActive,
          rgb: { r: rgbState.r, g: rgbState.g, b: rgbState.b, contrast: rgbState.contrast }
        };
        collectedItems.push({ x: prop.x, y: prop.y, patch: patch32, meta: metaObj });
        const prob = Math.min(0.99, LensAI.predictPatch(patch32, { prismShift: prop.prismShift }) + sensorBonus);
        const conf = Math.min(99, Math.round(prob * 100));
        if (conf >= minThreshold) aiCandidates.push({ x: prop.x, y: prop.y, conf: conf, patch: patch32, meta: metaObj });
      }

      if (collectedItems.length > 0) latestCandidateItems = collectedItems;

      const nextHistory = [];
      const confirmedTargets = [];
      for (const cand of aiCandidates) {
        const prevMatch = trackHistory.find(h => Math.hypot(h.x - cand.x, h.y - cand.y) < 28);
        const hits = prevMatch ? prevMatch.hits + 1 : 1;
        nextHistory.push({ x: cand.x, y: cand.y, hits: hits });
        if (hits >= 2) confirmedTargets.push(cand);
      }
      trackHistory = nextHistory;

      if (confirmedTargets.length > 0) {
        confirmedTargets.sort((a, b) => b.conf - a.conf);
        const bestConf = confirmedTargets.at(0).conf;
        lastTargets = confirmedTargets.filter(item => bestConf - item.conf <= 18).slice(0, 2);
        lastDetectTime = now;

        if (!isAdminMode && (now - lastAutoSubmitTime > 9000)) {
          lastAutoSubmitTime = now;
          const topItem = confirmedTargets.at(0);
          const thumbUrl = captureTargetThumbnail(topItem.x, topItem.y, topItem.meta);
          LensAI.submitToPendingQueue(topItem.patch, true, 'user', thumbUrl, topItem.meta);
        }
      }
    }
  }

  if (backendUrl && (now - lastBackendSyncTime > 700) && !isOnnxBusy) {
    lastBackendSyncTime = now;
    onnxCapCtx.drawImage(
      video,
      fullGuide.bx, fullGuide.by, fullGuide.boxW, fullGuide.boxH,
      0, 0, 640, 640
    );
    syncDetectionWithBackend({
      version: APP_VERSION,
      confidence: 50,
      position: { x: 0, y: 0 },
      guideBox: fullGuide,
      meta: { irSensor: mockIrActive, rfSensor: mockRfActive },
      image_b64: onnxCapCanvas.toDataURL('image/jpeg', 0.58)
    });
  }


  for (let k = 0; k < pixelCount; k++) temporalAvg[k] = (temporalAvg[k] * 6 + currGray[k] * 2) >> 3;
  const holdMs = isConstantTorchMode ? 240 : Math.max(340, Number(intervalInput.value) * 2 + 120);
  const activeAi = (lastTargets.length > 0 && now - lastDetectTime < holdMs) ? lastTargets : [];
  const activeOnnx = (lastOnnxTargets.length > 0 && now - lastOnnxTime < 2000) ? lastOnnxTargets : [];
  drawOverlay(vw, vh, fullGuide, [...activeAi, ...activeOnnx]);

  if (isRecording) {
    if (recCanvas.width !== vw || recCanvas.height !== vh) { recCanvas.width = vw; recCanvas.height = vh; }
    if (rgbState.isCustom) recCtx.drawImage(renderCanvas, 0, 0, vw, vh);
    else recCtx.drawImage(video, 0, 0, vw, vh);
    recCtx.drawImage(canvas, 0, 0, vw, vh);
    drawRecordedMenuUI(vw, vh);
  }
}
