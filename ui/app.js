/* VisIA · Interfaz de inspección — Equipo Camisas (PC12 Inyectado), Reto IMACASA.
 *
 * Consume el servicio de inferencia de la Entrega 2:
 *   GET  /health   (sin auth)      -> estado del servicio
 *   GET  /info     (Basic Auth)    -> valida las credenciales del login y trae metadatos
 *   POST /predict  (Basic Auth)    -> veredicto + detecciones (modo c)
 *
 * Organización del archivo
 *   1. Configuración (clases, estaciones, métricas del modelo)
 *   2. Estado y utilidades
 *   3. Cliente de la API (+ modo demo)
 *   4. Login y sesión
 *   5. Navegación
 *   6. Inspección
 *   7. Historial
 *   8. Estaciones
 *   9. Modelo y servicio
 *  10. Arranque
 */
'use strict';

/* =====================================================================
 * 1. CONFIGURACIÓN
 * ===================================================================== */

const CLASSES = {
  mal_desbarbado: {
    name: 'Mal desbarbado', color: '#f59e0b',
    desc: 'Rebaba, exceso de plástico o colada en los bordes o en la unión con la hoja.',
    action: 'Revisar operación de desbarbado y desgaste en el borde del molde.',
  },
  abolladura_mal_inyectado: {
    name: 'Mal inyectado', color: '#e0368a',
    desc: 'Abolladura, rechupe, marcas de flujo o plástico dañado junto al remache.',
    action: 'Revisar presión, temperatura y tiempo de enfriamiento en la inyectora.',
  },
  desfase: {
    name: 'Desfase de cacha', color: '#3b82f6',
    desc: 'Escalón o separación visible entre las dos mitades de la cacha.',
    action: 'Revisar cierre, guías y alineación entre mitades del molde.',
  },
};
const UNKNOWN_CLASS = { name: 'Defecto', color: '#64748b', desc: 'Clase no reconocida por la interfaz.' };
const cls = (label) => CLASSES[label] || { ...UNKNOWN_CLASS, name: label ? prettify(label) : UNKNOWN_CLASS.name };

const STATUS = {
  OK:          { label: 'OK',          css: 'ok',  title: 'Pieza aprobada' },
  POR_REVISAR: { label: 'Por revisar', css: 'rev', title: 'Requiere revisión de QA' },
  DEFECTO:     { label: 'Defecto',     css: 'bad', title: 'Pieza rechazada' },
};

const THRESHOLDS = { review: 0.12, defect: 0.35, minArea: 150 };

const STATIONS = [
  {
    code: 'PC12', name: 'Inyectado', active: true,
    desc: 'Cachas inyectadas (puras y con remaches). Modelo YOLOv8s-seg en producción de demo.',
    points: [
      { name: 'Desfase de cacha', how: 'model', note: 'Clase desfase · también aparece en PC10' },
      { name: 'Mal inyectado', how: 'model', note: 'Clase abolladura_mal_inyectado: huellas, rechupes, líneas de flujo' },
      { name: 'Mal desbarbado', how: 'model', note: 'Clase mal_desbarbado' },
      { name: 'Dimensiones fuera de especificación', how: 'instr', note: 'Calibrador y regla; requiere escala px→mm que las fotos actuales no tienen' },
      { name: 'Pollera tapada', how: 'out', note: 'Fuera del alcance de esta versión' },
      { name: 'Óxido en hoja', how: 'out', note: 'Fuera del alcance de esta versión' },
    ],
  },
  {
    code: 'PC08', name: 'Enderezado', active: false,
    desc: 'Hoja sin cacha. Se integra con el mismo contrato /predict y un modelo propio.',
    points: [
      { name: 'Golpes', how: 'plan', note: 'Luz rasante' },
      { name: 'Huellas', how: 'plan', note: 'Vista superior' },
      { name: 'Poros', how: 'plan', note: 'Luz rasante y alta resolución' },
      { name: 'Ondulado del lomo', how: 'plan', note: 'Vista de perfil' },
      { name: 'Enconchados', how: 'plan', note: 'Luz rasante' },
      { name: 'Torcido', how: 'plan', note: 'Vista de perfil y escala' },
      { name: 'Mal pulido', how: 'plan', note: 'Vista superior' },
      { name: 'Hoja ampollada / quemada', how: 'plan', note: 'Vista superior' },
    ],
  },
  {
    code: 'PC10', name: 'Montaje', active: false,
    desc: 'Cachas remachadas. Comparte la clase de desfase con PC12.',
    points: [
      { name: 'Largo fuera de tolerancia', how: 'plan', note: 'Escala px→mm' },
      { name: 'Ancho fuera de tolerancia', how: 'plan', note: 'Escala px→mm' },
      { name: 'Espesor fuera de medida', how: 'instr', note: 'Calibrador: no se ve desde arriba' },
      { name: 'Mal acabado', how: 'plan', note: 'Vista superior' },
      { name: 'Mal ajuste', how: 'plan', note: 'Vista de perfil' },
      { name: 'Mal remachado', how: 'plan', note: 'Vista superior' },
      { name: 'Remaches con óxido', how: 'plan', note: 'Vista superior' },
      { name: 'Desface de cacha', how: 'plan', note: 'Reutiliza la clase desfase de PC12' },
    ],
  },
];
const HOW = {
  model: ['model', 'Modelo IA'],
  instr: ['instr', 'Instrumento'],
  out:   ['out', 'Fuera de alcance'],
  plan:  ['plan', 'Planificado'],
};

const SAMPLES = ['IMG_2870.jpeg', 'IMG_2754.jpeg', 'IMG_2677.jpeg', 'IMG_2255.HEIC', 'IMG_2282.HEIC', 'IMG_5316.HEIC'];

// Métricas del README del repositorio (evaluación oficial del modelo best_pc12_800)
const MODEL_FACTS = {
  name: 'YOLOv8s-seg', file: 'best_pc12_800.onnx', imgsz: 800,
  dataset: { total: 571, train: 396, val: 88, test: 87 },
  splits: [
    { split: 'Validación', n: 88, boxMap50: 0.673, maskMap50: 0.647, precision: '0.884 / 0.859' },
    { split: 'Prueba', n: 87, boxMap50: 0.425, maskMap50: 0.402, precision: '0.634 / 0.634' },
  ],
  latency: { gpu: 39.5, cpu: 331.5 },
  thresholdTable: [
    { conf: 0.12, fpr: '6/48 (12.5%)', fnr: '7/39 (17.9%)', capture: '82.1%', note: 'Umbral de revisión' },
    { conf: 0.25, fpr: '4/48 (8.3%)',  fnr: '13/39 (33.3%)', capture: '66.7%', note: '' },
    { conf: 0.35, fpr: '1/48 (2.1%)',  fnr: '15/39 (38.5%)', capture: '61.5%', note: 'Umbral de defecto' },
    { conf: 0.45, fpr: '0/48 (0.0%)',  fnr: '21/39 (53.8%)', capture: '46.2%', note: '' },
  ],
};

const HISTORY_KEY = 'visia.history.v1';
const SESSION_KEY = 'visia.session.v1';
const HISTORY_MAX = 120;

/* =====================================================================
 * 2. ESTADO Y UTILIDADES
 * ===================================================================== */

const S = {
  staticBuild: !!window.VISIA_STATIC,      // copia publicada sin servidor
  base: '',                                // URL del servicio
  auth: null,                              // "Basic xxx"
  user: '',
  info: null,                              // respuesta de /info
  demo: false,
  health: 'unknown',                       // up | down | unknown
  station: 'PC12',
  view: 'inspect',
  current: null,                           // inspección en pantalla
  busy: false,
  history: [],
  overlay: { masks: true, boxes: true, labels: true },
  filters: null,
  qaEditing: false,
};

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (x, d = 1) => (x == null || isNaN(x) ? '—' : (x * 100).toFixed(d) + '%');
const pad = (n) => String(n).padStart(2, '0');
const dateKey = (d) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
const fmtDateTime = (ts) => {
  const d = new Date(ts);
  return `${pad(d.getDate())}/${pad(d.getMonth() + 1)}/${d.getFullYear()} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
};
const fmtTime = (ts) => { const d = new Date(ts); return `${pad(d.getHours())}:${pad(d.getMinutes())}`; };
function prettify(label) { return String(label).replace(/_/g, ' ').replace(/^\w/, (c) => c.toUpperCase()); }
const finalStatus = (e) => (e.qa ? e.qa.status : e.status);

const store = {
  get(area, key) { try { return JSON.parse(window[area].getItem(key)); } catch { return null; } },
  set(area, key, val) {
    try { val == null ? window[area].removeItem(key) : window[area].setItem(key, JSON.stringify(val)); return true; }
    catch { return false; }
  },
};

function toast(msg) {
  const root = $('toast-root');
  root.innerHTML = `<div class="toast">${esc(msg)}</div>`;
  clearTimeout(toast.t);
  toast.t = setTimeout(() => (root.innerHTML = ''), 2800);
}

async function copyText(text) {
  try { await navigator.clipboard.writeText(text); toast('Copiado al portapapeles'); }
  catch { toast('No se pudo copiar automáticamente'); }
}

function openModal(html, { narrow = false, wide = false } = {}) {
  $('modal-root').innerHTML = `<div class="modal-bg" id="modal-bg"><div class="card modal ${narrow ? 'narrow' : ''} ${wide ? 'dash-modal' : ''}" role="dialog" aria-modal="true">${html}</div></div>`;
  $('modal-bg').addEventListener('click', (e) => { if (e.target.id === 'modal-bg' || e.target.closest('[data-close]')) closeModal(); });
}
function closeModal() { $('modal-root').innerHTML = ''; }
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeModal(); });

const ICON = {
  copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg>',
  chev: '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M9 6l6 6-6 6"/></svg>',
};

/* =====================================================================
 * 3. CLIENTE DE LA API (+ MODO DEMO)
 * ===================================================================== */

function normalizeBase(url) {
  const u = (url || '').trim().replace(/\/+$/, '');
  if (!u) return '';
  return /^https?:\/\//i.test(u) ? u : `https://${u}`;
}

async function apiFetch(path, { method = 'GET', body, auth = true, timeout = 60000, headers: extraHeaders = {} } = {}) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeout);
  const headers = { 'X-VisIA-Client': 'web', ...extraHeaders };
  if (auth && S.auth) headers.Authorization = S.auth;
  try {
    return await fetch(S.base + path, { method, body, headers, signal: ctrl.signal, cache: 'no-store' });
  } finally {
    clearTimeout(timer);
  }
}

async function checkHealth() {
  if (S.demo || S.staticBuild) { S.health = 'unknown'; renderConnection(); return S.health; }
  try {
    const r = await apiFetch('/health', { auth: false, timeout: 6000 });
    const j = r.ok ? await r.json() : null;
    S.health = j && j.status === 'ok' ? 'up' : 'down';
  } catch {
    S.health = 'down';
  }
  renderConnection();
  return S.health;
}

/** Convierte la respuesta de /predict (o la del endpoint /api/v1/pc12/inspect) a un formato único. */
function normalizeResult(r) {
  let status, verdict, confidence, primary, dets, size, ms;
  if (r.verdict !== undefined) {                      // contrato de la Entrega 2
    verdict = r.verdict;
    status = r.status || (r.verdict === 'OK' ? 'OK' : 'DEFECTO');
    confidence = r.confidence;
    size = r.image_size;
    ms = r.inference_ms;
    dets = (r.detections || []).map((d) => ({
      label: d.label || null,
      score: d.score,
      status: d.status || (status === 'POR_REVISAR' ? 'POR_REVISAR' : 'DEFECTO'),
      bbox: d.bbox,
      polygon: d.polygon || [],
      area: d.area_px ?? null,
    }));
    primary = r.primary_label ?? (dets[0] ? dets[0].label : null);
  } else if (r.veredicto !== undefined) {             // InspectionResult de inference_service.py
    status = { OK: 'OK', 'Por revisar': 'POR_REVISAR', Defecto: 'DEFECTO' }[r.veredicto];
    verdict = status === 'OK' ? 'OK' : 'DEFECTO';
    confidence = r.confianza;
    size = [r.imagen_ancho, r.imagen_alto];
    ms = r.latencia_ms;
    dets = (r.detecciones || []).map((d) => ({
      label: d.clase, score: d.confianza,
      status: d.estado === 'Defecto' ? 'DEFECTO' : 'POR_REVISAR',
      bbox: [d.bbox.x1, d.bbox.y1, d.bbox.x2 - d.bbox.x1, d.bbox.y2 - d.bbox.y1],
      polygon: d.poligono || [], area: d.area_px,
    }));
    primary = r.tipo_defecto;
  } else {
    throw new Error('La respuesta del servicio no tiene el formato esperado.');
  }
  const raw = { ...r }; delete raw.preview;
  return {
    status, verdict, confidence, primary, detections: dets,
    imageSize: size, ms, mode: r.mode || 'c', model: r.model || MODEL_FACTS.file,
    historyId: r.history_id || null,
    preview: r.preview || null, raw,
  };
}

const needsServerPreview = (name, file) =>
  /\.(heic|heif)$/i.test(name) || (file && file.type && !/^image\/(jpeg|png|webp|gif|bmp)$/i.test(file.type));

async function predict(file, name) {
  if (S.demo) return predictDemo(name);
  const fd = new FormData();
  fd.append('file', file, name);
  const q = needsServerPreview(name, file) ? '?preview=true' : '';
  let r;
  try {
    r = await apiFetch('/predict' + q, { method: 'POST', body: fd, timeout: 90000 });
  } catch (e) {
    throw new Error(e.name === 'AbortError' ? 'El servicio tardó demasiado en responder.' : 'No se pudo conectar con el servicio de inferencia.');
  }
  if (r.status === 401) { forceLogout('La sesión expiró o las credenciales cambiaron.'); throw new Error('Sesión no válida.'); }
  if (!r.ok) {
    let detail = '';
    try { detail = (await r.json()).detail; } catch { /* sin cuerpo */ }
    throw new Error(`El servicio respondió ${r.status}${detail ? ': ' + detail : ''}.`);
  }
  return normalizeResult(await r.json());
}

async function predictDemo(name) {
  const data = window.VISIA_DEMO && window.VISIA_DEMO.results[name];
  if (!data) throw new Error('En modo demo solo se pueden analizar las imágenes de prueba. Conecta el servicio para analizar tus propias fotos.');
  await new Promise((res) => setTimeout(res, 650));
  const res = normalizeResult(JSON.parse(JSON.stringify(data.response)));
  res.preview = data.preview;
  return res;
}

/* =====================================================================
 * 4. LOGIN Y SESIÓN
 * ===================================================================== */

function setupLogin() {
  const defaultBase = /^https?:/.test(location.protocol) && !S.staticBuild ? location.origin : '';
  const saved = store.get('localStorage', 'visia.server');
  $('login-server').value = saved || defaultBase;
  S.base = normalizeBase($('login-server').value);

  $('login-pass-toggle').addEventListener('click', () => {
    const p = $('login-pass'); const show = p.type === 'password';
    p.type = show ? 'text' : 'password';
    $('login-pass-toggle').textContent = show ? 'Ocultar' : 'Mostrar';
  });
  $('login-server').addEventListener('change', () => { S.base = normalizeBase($('login-server').value); updateLoginHealth(); });
  $('login-form').addEventListener('submit', onLogin);
  $('login-demo').addEventListener('click', () => enterDemo());

  if (!window.VISIA_DEMO) $('login-demo').classList.add('hidden');
  if (S.staticBuild) {
    $('login-adv').classList.add('hidden');
    $('login-demo-note').classList.remove('hidden');
    $('login-demo-note').innerHTML = '<b>Copia publicada para revisión.</b> No está conectada al servicio de inferencia, así que el login real no funciona aquí. Usa el modo demo: muestra resultados reales del modelo sobre las imágenes de prueba, calculados de antemano.';
    setLoginHealth('unknown', 'Sin servidor en esta copia');
  } else {
    if (!S.base) $('login-adv').open = true;
    updateLoginHealth();
  }
}

function setLoginHealth(state, text) {
  const chip = $('login-health');
  chip.className = 'status-chip ' + (state === 'up' ? 'up' : state === 'down' ? 'down' : '');
  chip.lastElementChild.textContent = text;
}

async function updateLoginHealth() {
  if (!S.base) { setLoginHealth('down', 'Indica la URL del servidor'); return; }
  setLoginHealth('unknown', 'Verificando servicio…');
  const h = await checkHealth();
  setLoginHealth(h, h === 'up' ? 'Servicio en línea' : 'Servicio sin respuesta');
}

async function onLogin(e) {
  e.preventDefault();
  const err = $('login-error');
  const user = $('login-user').value.trim();
  const pass = $('login-pass').value;
  err.textContent = '';
  if (S.staticBuild) { err.textContent = 'Esta copia no tiene servidor. Entra en modo demo.'; return; }
  if (!user || !pass) { err.textContent = 'Escribe usuario y contraseña.'; return; }
  S.base = normalizeBase($('login-server').value);
  if (!S.base) { err.textContent = 'Falta la URL del servidor de inferencia.'; $('login-adv').open = true; return; }

  const btn = $('login-submit');
  btn.disabled = true; btn.textContent = 'Verificando…';
  S.auth = 'Basic ' + btoa(unescape(encodeURIComponent(`${user}:${pass}`)));
  try {
    const r = await apiFetch('/info', { timeout: 12000 });
    if (r.status === 401) throw new Error('Usuario o contraseña incorrectos.');
    if (!r.ok) throw new Error(`El servicio respondió ${r.status} en /info.`);
    S.info = await r.json();
    S.user = user; S.demo = false;
    store.set('localStorage', 'visia.server', S.base);
    store.set('sessionStorage', SESSION_KEY, { base: S.base, auth: S.auth, user, demo: false });
    $('login-pass').value = '';
    enterApp();
  } catch (ex) {
    S.auth = null;
    err.textContent = ex instanceof TypeError || ex.name === 'AbortError'
      ? `No se pudo conectar con ${S.base}. Revisa la URL o que el túnel esté activo.`
      : ex.message;
  } finally {
    btn.disabled = false; btn.textContent = 'Entrar';
  }
}

function enterDemo() {
  S.demo = true; S.user = 'demo'; S.auth = null; S.info = null;
  store.set('sessionStorage', SESSION_KEY, { demo: true, user: 'demo' });
  enterApp();
}

function logout() {
  store.set('sessionStorage', SESSION_KEY, null);
  S.auth = null; S.info = null; S.demo = false; S.current = null;
  clearInterval(S.healthTimer);
  $('app').classList.add('hidden');
  $('login').classList.remove('hidden');
  if (!S.staticBuild) updateLoginHealth();
}

function forceLogout(msg) {
  logout();
  $('login-error').textContent = msg;
}

async function restoreSession() {
  const s = store.get('sessionStorage', SESSION_KEY);
  if (!s) return false;
  if (s.demo && window.VISIA_DEMO) { S.demo = true; S.user = 'demo'; enterApp(); return true; }
  if (!s.auth || S.staticBuild) return false;
  S.base = s.base; S.auth = s.auth; S.user = s.user;
  try {
    const r = await apiFetch('/info', { timeout: 8000 });
    if (!r.ok) throw new Error();
    S.info = await r.json();
    enterApp();
    return true;
  } catch {
    S.auth = null;
    return false;
  }
}

function enterApp() {
  $('login').classList.add('hidden');
  $('app').classList.remove('hidden');
  $('me-name').textContent = S.demo ? 'Modo demo' : S.user;
  $('me-role').textContent = S.demo ? 'Resultados precalculados' : `Equipo ${S.info?.equipo || 'Camisas'}`;
  $('me-avatar').textContent = S.demo ? 'D' : S.user.slice(0, 2);
  loadHistory();
  renderStationPicker();
  renderSamples();
  resetInspection();
  go(S.view || 'inspect');
  checkHealth();
  clearInterval(S.healthTimer);
  if (!S.demo) S.healthTimer = setInterval(checkHealth, 30000);
}

function renderConnection() {
  const box = $('side-conn');
  if (!box) return;
  let css = '', text = '', sub = '';
  if (S.demo) { css = 'demo'; text = 'Modo demo'; sub = 'Sin conexión al servicio'; }
  else if (S.health === 'up') { css = 'up'; text = 'Servicio en línea'; sub = S.base.replace(/^https?:\/\//, ''); }
  else if (S.health === 'down') { css = 'down'; text = 'Servicio sin respuesta'; sub = S.base.replace(/^https?:\/\//, ''); }
  else { text = 'Verificando…'; }
  box.className = 'conn ' + css;
  $('side-conn-text').textContent = text;
  $('side-conn-sub').textContent = sub;
}

/* =====================================================================
 * 5. NAVEGACIÓN
 * ===================================================================== */

function go(view) {
  S.view = view;
  document.querySelectorAll('.nav-item').forEach((b) => b.classList.toggle('on', b.dataset.view === view));
  document.querySelectorAll('.view').forEach((v) => v.classList.toggle('on', v.id === 'view-' + view));
  if (view === 'history') { renderHistory(); if (!S.demo && !S.staticBuild) loadHistory(); }
  if (view === 'stations') { renderStations(); if (!S.demo && !S.staticBuild) loadHistory(); }
  if (view === 'model') renderModel();
  window.scrollTo(0, 0);
}
document.querySelectorAll('.nav-item').forEach((b) => b.addEventListener('click', () => go(b.dataset.view)));

/* =====================================================================
 * 6. INSPECCIÓN
 * ===================================================================== */

function renderStationPicker() {
  $('station-picker').innerHTML = STATIONS.map((s) =>
    `<button data-st="${s.code}" class="${s.code === S.station ? 'on' : ''}" ${s.active ? '' : 'disabled title="Estación aún no conectada al servicio"'}>
      ${s.code} · ${s.name}</button>`).join('');
}

function renderSamples() {
  const demo = window.VISIA_DEMO;
  $('samples-grid').innerHTML = SAMPLES.map((name) => {
    const thumb = demo && demo.results[name] ? demo.results[name].thumb : null;
    const isJpeg = /\.(jpe?g|png)$/i.test(name);
    const src = thumb || (!S.demo && isJpeg ? `${S.base}/samples/${encodeURIComponent(name)}` : null);
    return `<button class="sample" data-sample="${esc(name)}" title="Analizar ${esc(name)}">
      <div class="ph" ${src ? `style="background-image:url('${src}')"` : ''}>${src ? '' : 'HEIC'}</div>
      <span>${esc(name)}</span></button>`;
  }).join('');
}

function resetInspection() {
  S.current = null; S.busy = false; S.qaEditing = false;
  $('inspect-empty').classList.remove('hidden');
  $('inspect-viewer').classList.add('hidden');
  $('stage').innerHTML = '';
  renderResultPanel();
}

// ---- entrada de imágenes
$('pick-file').addEventListener('click', () => $('file-input').click());
$('take-photo').addEventListener('click', () => $('camera-input').click());
['file-input', 'camera-input'].forEach((id) => $(id).addEventListener('change', (e) => {
  const f = e.target.files[0]; e.target.value = '';
  if (f) inspectFile(f, f.name || 'captura.jpg');
}));
const drop = $('drop');
['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (e) => { const f = e.dataTransfer.files[0]; if (f) inspectFile(f, f.name); });
$('samples-grid').addEventListener('click', async (e) => {
  const b = e.target.closest('[data-sample]'); if (!b || S.busy) return;
  const name = b.dataset.sample;
  if (S.demo) return inspectFile(null, name);
  try {
    const r = await fetch(`${S.base}/samples/${encodeURIComponent(name)}`);
    if (!r.ok) throw new Error();
    const blob = await r.blob();
    inspectFile(new File([blob], name, { type: blob.type }), name);
  } catch {
    toast('No se encontró la imagen de prueba en el servidor (carpeta pruebas/).');
  }
});
$('station-picker').addEventListener('click', (e) => { const b = e.target.closest('[data-st]'); if (b && !b.disabled) { S.station = b.dataset.st; renderStationPicker(); } });
$('viewer-new').addEventListener('click', resetInspection);
$('viewer-zoom').addEventListener('click', () => {
  if (!S.current?.src) return;
  openModal(`<div class="modal-head"><b>${esc(S.current.name)}</b><button class="btn sm x" data-close>Cerrar</button></div>
    <div class="modal-body" style="background:#1c1f22;display:grid;place-items:center">${figureHTML(S.current.src, S.current.result, { ...S.overlay, maxH: '80vh' })}</div>`);
});
[['show-masks', 'masks'], ['show-boxes', 'boxes'], ['show-labels', 'labels']].forEach(([id, key]) =>
  $(id).addEventListener('change', (e) => { S.overlay[key] = e.target.checked; redrawOverlay(); }));

async function inspectFile(file, name) {
  if (S.busy) return;
  if (S.demo && !(window.VISIA_DEMO && window.VISIA_DEMO.results[name])) {
    toast('En modo demo solo funcionan las imágenes de prueba.');
    return;
  }
  S.busy = true; S.qaEditing = false;
  const localSrc = file && !needsServerPreview(name, file) ? URL.createObjectURL(file) : null;
  S.current = { name, src: localSrc, result: null, error: null, entryId: null, file };
  $('inspect-empty').classList.add('hidden');
  $('inspect-viewer').classList.remove('hidden');
  $('viewer-file').textContent = name;
  $('stage').innerHTML = (localSrc ? figureHTML(localSrc, null, S.overlay) : '<div class="no-preview">Preparando imagen…</div>')
    + '<div class="busy"><div><div class="spin"></div>Analizando con el modelo…</div></div>';
  renderResultPanel();

  try {
    const result = await predict(file, name);
    S.current.result = result;
    S.current.src = localSrc || result.preview;
    $('stage').innerHTML = S.current.src
      ? figureHTML(S.current.src, result, S.overlay)
      : '<div class="no-preview">El navegador no puede mostrar este formato.<br>El resultado del modelo está a la derecha.</div>';
    const img = $('stage').querySelector('img');
    const entry = buildEntry(name, result);
    S.current.entryId = entry.id;
    addHistory(entry);
    if (img) {
      const done = async () => { entry.thumb = await makeThumb(img); saveHistory(); };
      img.complete ? done() : img.addEventListener('load', done, { once: true });
    }
    if (!S.demo && !S.staticBuild) loadHistory();
  } catch (ex) {
    S.current.error = ex.message;
    $('stage').querySelector('.busy')?.remove();
  } finally {
    S.busy = false;
    renderResultPanel();
    attachHoverHighlight();
  }
}

// ---- dibujo de la imagen con máscaras, cajas y etiquetas (coordenadas en píxeles de la imagen original)
function overlaySVG(result, opts = {}) {
  if (!result || !result.imageSize) return '';
  const [W, H] = result.imageSize;
  const fs = Math.max(W, H) * 0.022;
  const dets = result.detections;

  // 1) formas: máscara y caja de cada detección
  const shapes = dets.map((d, i) => {
    const c = cls(d.label).color;
    const dashed = d.status === 'POR_REVISAR' ? 'stroke-dasharray="7 5"' : '';
    const [x, y, w, h] = d.bbox;
    let g = '';
    if (opts.masks !== false && d.polygon && d.polygon.length > 2) {
      g += `<polygon points="${d.polygon.map((p) => p.join(',')).join(' ')}" fill="${c}" fill-opacity=".32" stroke="${c}" stroke-width="2" vector-effect="non-scaling-stroke"/>`;
    }
    if (opts.boxes !== false) {
      g += `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="${c}" stroke-width="${opts.small ? 2 : 2.5}" ${dashed} vector-effect="non-scaling-stroke"/>`;
    }
    return `<g class="det" data-i="${i}">${g}</g>`;
  }).join('');

  // 2) etiquetas encima de todo; la de mayor confianza conserva su lugar y las demás se desplazan si chocan
  let labels = '';
  if (opts.labels !== false && !opts.small) {
    const placed = [];
    const hit = (a, b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
    const order = dets.map((d, i) => i).sort((a, b) => dets[b].score - dets[a].score);
    const parts = [];
    order.forEach((i) => {
      const d = dets[i];
      const [x, y, , h] = d.bbox;
      const text = `${cls(d.label).name} ${Math.round(d.score * 100)}%`;
      const r = { w: text.length * fs * 0.56 + fs * 0.8, h: fs * 1.5 };
      r.x = Math.min(Math.max(0, x), W - r.w);
      r.y = y - r.h - fs * 0.25 > 0 ? y - r.h - fs * 0.25 : Math.min(H - r.h, y + h + fs * 0.25);
      for (let k = 0; k < 12 && placed.some((p) => hit(p, r)); k++) r.y = Math.min(H - r.h, r.y + r.h + fs * 0.2);
      placed.push(r);
      parts[i] = `<g class="det" data-i="${i}"><rect x="${r.x}" y="${r.y}" width="${r.w}" height="${r.h}" rx="${fs * 0.3}" fill="${cls(d.label).color}"/>
        <text x="${r.x + fs * 0.4}" y="${r.y + r.h * 0.7}" font-size="${fs}" font-family="Inter, system-ui, sans-serif" font-weight="600" fill="#fff">${esc(text)}</text></g>`;
    });
    labels = parts.join('');
  }
  return `<svg class="overlay" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">${shapes}${labels}</svg>`;
}

function figureHTML(src, result, opts) {
  const style = opts.maxH ? `style="max-height:${opts.maxH}"` : '';
  return `<div class="figure"><img src="${src}" alt="Machete inspeccionado" ${style}>${overlaySVG(result, opts)}</div>`;
}

function redrawOverlay() {
  const fig = $('stage').querySelector('.figure');
  if (!fig || !S.current?.result) return;
  fig.querySelector('svg')?.remove();
  fig.insertAdjacentHTML('beforeend', overlaySVG(S.current.result, S.overlay));
}

function attachHoverHighlight() {
  document.querySelectorAll('#result-panel [data-det]').forEach((el) => {
    el.addEventListener('mouseenter', () => {
      const svg = $('stage').querySelector('svg.overlay'); if (!svg) return;
      svg.classList.add('dim');
      svg.querySelectorAll(`.det[data-i="${el.dataset.det}"]`).forEach((g) => g.classList.add('hl'));
    });
    el.addEventListener('mouseleave', () => {
      const svg = $('stage').querySelector('svg.overlay'); if (!svg) return;
      svg.classList.remove('dim');
      svg.querySelectorAll('.det.hl').forEach((d) => d.classList.remove('hl'));
    });
  });
}

// ---- panel de resultado
function renderResultPanel() {
  const p = $('result-panel');
  const cur = S.current;

  if (!cur) {
    p.innerHTML = `<div class="result-empty">
      <h3>Resultado</h3>
      <p class="muted" style="margin:0">Carga una foto o elige una imagen de prueba. El modelo localiza cada defecto y la interfaz decide uno de tres estados:</p>
      <div class="states">
        <div class="state-row"><span class="pill ok">OK</span><span>Ninguna región sospechosa supera ${THRESHOLDS.review}. La pieza pasa.</span></div>
        <div class="state-row"><span class="pill rev">Por revisar</span><span>Hay regiones entre ${THRESHOLDS.review} y ${THRESHOLDS.defect}. QA confirma a simple vista.</span></div>
        <div class="state-row"><span class="pill bad">Defecto</span><span>Al menos una región con confianza ≥ ${THRESHOLDS.defect}. La pieza se rechaza.</span></div>
      </div>
      <p class="faint" style="font-size:12.5px;margin:16px 0 0">Se descartan máscaras menores a ${THRESHOLDS.minArea} px para evitar falsos positivos en bordes y logos.</p>
    </div>`;
    return;
  }

  if (S.busy) {
    p.innerHTML = `<div class="result-empty"><h3>Analizando…</h3><p class="muted" style="margin:0">Enviando la imagen a <code>/predict</code>${S.demo ? ' (modo demo)' : ''}.</p></div>`;
    return;
  }

  if (cur.error) {
    p.innerHTML = `<div class="result-empty">
      <h3 style="color:var(--bad)">No se pudo inspeccionar la pieza</h3>
      <p class="muted">${esc(cur.error)}</p>
      <div style="display:flex;gap:8px">${cur.file || S.demo ? '<button class="btn sm" id="retry">Reintentar</button>' : ''}<button class="btn sm ghost" id="back">Elegir otra imagen</button></div>
    </div>`;
    $('retry')?.addEventListener('click', () => inspectFile(cur.file, cur.name));
    $('back').addEventListener('click', resetInspection);
    return;
  }

  const r = cur.result;
  const entry = S.history.find((e) => e.id === cur.entryId);
  const st = STATUS[r.status];
  const primaryName = r.primary ? cls(r.primary).name : null;
  const what = r.status === 'OK' ? 'Sin defectos detectados'
    : r.status === 'POR_REVISAR' ? `Posible ${primaryName ? primaryName.toLowerCase() : 'defecto'}`
    : primaryName;
  const confColor = r.status === 'OK' ? 'var(--ok)' : r.status === 'POR_REVISAR' ? 'var(--rev)' : 'var(--bad)';

  p.innerHTML = `
    <div class="verdict ${st.css}">
      <div class="label">${st.title}</div>
      <div class="big">${st.label}</div>
      <div class="what">${esc(what)}</div>
      <div class="conf">
        <div class="row"><span>Confianza${r.status === 'OK' ? ' en OK' : ''}</span><b class="num">${pct(r.confidence)}</b></div>
        <div class="track"><i style="width:${Math.round((r.confidence || 0) * 100)}%;background:${confColor}"></i></div>
      </div>
    </div>
    <div class="meta">
      <div><div class="k">Estación</div>${esc(S.station)} · Inyectado</div>
      <div><div class="k">Latencia del modelo</div><span class="num">${r.ms != null ? Math.round(r.ms) + ' ms' : '—'}</span></div>
      <div><div class="k">Resolución</div><span class="num">${r.imageSize ? r.imageSize.join(' × ') : '—'}</span></div>
      <div><div class="k">Veredicto en la API</div><code>${esc(r.verdict)}</code> · modo ${esc(r.mode)}</div>
    </div>
    <div class="section">
      <h4>Detecciones <span class="faint num">${r.detections.length}</span></h4>
      ${r.detections.length ? r.detections.map((d, i) => `
        <div class="det-item" data-det="${i}">
          <span class="sw" style="background:${cls(d.label).color}"></span>
          <div class="nm" title="${esc(cls(d.label).desc)}">${esc(cls(d.label).name)}<small>${d.area != null ? 'Área ' + d.area.toLocaleString('es') + ' px' : ''}${d.status === 'POR_REVISAR' ? ' · confianza baja' : ''}</small></div>
          <span class="pill ${STATUS[d.status].css}">${STATUS[d.status].label}</span>
          <span class="sc num">${Math.round(d.score * 100)}%</span>
        </div>`).join('')
      : `<p class="muted" style="margin:0;font-size:13px">El modelo no encontró regiones por encima del umbral de revisión (${THRESHOLDS.review}).</p>`}
    </div>
    <div class="section">${qaHTML(r, entry)}</div>
    <div class="section">
      <details class="raw"><summary><span class="chev">${ICON.chev}</span>Respuesta JSON de /predict<span style="flex:1"></span><button class="btn sm ghost" id="copy-json" type="button">${ICON.copy}Copiar</button></summary>
        <pre class="json">${esc(JSON.stringify(r.raw, null, 2))}</pre></details>
    </div>`;

  $('copy-json').addEventListener('click', (e) => { e.preventDefault(); copyText(JSON.stringify(r.raw, null, 2)); });
  p.querySelectorAll('[data-qa]').forEach((b) => b.addEventListener('click', () => setQA(cur.entryId, b.dataset.qa)));
  $('qa-edit')?.addEventListener('click', () => { S.qaEditing = true; renderResultPanel(); attachHoverHighlight(); });
}

function qaHTML(r, entry) {
  const buttons = `<div class="btns"><button class="btn sm bad-outline" data-qa="DEFECTO">Es defecto</button><button class="btn sm ok-outline" data-qa="OK">Está OK</button></div>`;
  if (entry?.qa && !S.qaEditing) {
    const changed = entry.qa.status !== r.status;
    return `<div class="qa done"><p><b>Revisado por QA:</b> <span class="pill ${STATUS[entry.qa.status].css}">${STATUS[entry.qa.status].label}</span>
      <span class="faint">· ${esc(entry.qa.by)} · ${fmtTime(entry.qa.ts)}</span></p>
      <p class="muted" style="margin:0 0 8px">${changed ? 'La corrección queda marcada para el próximo reentrenamiento.' : 'QA confirmó el resultado del modelo.'}</p>
      <button class="linkish" id="qa-edit">Cambiar</button></div>`;
  }
  if (r.status === 'POR_REVISAR' || S.qaEditing) {
    return `<div class="qa"><p><b>${r.status === 'POR_REVISAR' ? 'El modelo no está seguro.' : 'Corregir el resultado.'}</b> Revisa la pieza y confirma:</p>${buttons}</div>`;
  }
  return `<button class="linkish" id="qa-edit">¿El resultado es incorrecto? Corregir</button>
    <p class="faint" style="font-size:12px;margin:6px 0 0">Las correcciones de QA se guardan como etiquetas para reentrenar el modelo.</p>`;
}

async function setQA(id, status) {
  const e = S.history.find((x) => x.id === id);
  if (!e) return;
  let qaObj = { status, by: S.user || 'QA', ts: Date.now() };
  if (!S.demo && !S.staticBuild) {
    try {
      const r = await apiFetch(`/history/${encodeURIComponent(id)}/qa`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status }),
        timeout: 10000,
      });
      if (r.ok) {
        const j = await r.json();
        if (j.qa) qaObj = j.qa;
      }
    } catch { /* fallback local */ }
  }
  e.qa = qaObj;
  S.qaEditing = false;
  saveHistory();
  toast(`Pieza marcada como ${STATUS[status].label}`);
  if (S.current?.entryId === id) { renderResultPanel(); attachHoverHighlight(); }
  if (S.view === 'history') renderHistory();
  if (S.view === 'stations') renderStations();
}

/* =====================================================================
 * 7. HISTORIAL (persistido en SQLite en el servidor; localStorage en demo)
 * ===================================================================== */

function buildEntry(name, r) {
  return {
    id: r.historyId || (Date.now().toString(36) + Math.random().toString(36).slice(2, 6)),
    ts: Date.now(), station: S.station, file: name, user: S.user, demo: S.demo,
    source: S.demo ? 'demo' : 'web',
    status: r.status, verdict: r.verdict, primary: r.primary, confidence: r.confidence,
    ms: r.ms, imageSize: r.imageSize, model: r.model,
    detections: r.detections.map((d) => ({ ...d, polygon: (d.polygon || []).slice(0, 80) })),
    thumb: null, qa: null,
  };
}

async function loadHistory() {
  if (S.demo || S.staticBuild) {
    S.history = store.get('localStorage', HISTORY_KEY) || [];
    updateHistoryCount();
    if (S.view === 'history') renderHistory();
    if (S.view === 'stations') renderStations();
    return;
  }
  try {
    const r = await apiFetch('/history?limit=500', { timeout: 10000 });
    if (r.status === 401) { forceLogout('La sesión expiró o las credenciales cambiaron.'); return; }
    if (r.ok) {
      const data = await r.json();
      S.history = Array.isArray(data.items) ? data.items : [];
      updateHistoryCount();
      if (S.view === 'history') renderHistory();
      if (S.view === 'stations') renderStations();
      return;
    }
  } catch { /* fallback a caché local */ }
  S.history = store.get('localStorage', HISTORY_KEY) || [];
  updateHistoryCount();
  if (S.view === 'history') renderHistory();
  if (S.view === 'stations') renderStations();
}
function saveHistory() {
  if (S.demo || S.staticBuild) {
    while (!store.set('localStorage', HISTORY_KEY, S.history) && S.history.length > 10) S.history.splice(-10);
  }
  updateHistoryCount();
}
function addHistory(e) {
  S.history = [e, ...S.history.filter((x) => x.id !== e.id)].slice(0, HISTORY_MAX);
  saveHistory();
}
function updateHistoryCount() { $('nav-history-count').textContent = S.history.length || ''; }

function makeThumb(img) {
  return new Promise((resolve) => {
    try {
      const max = 360, r = Math.min(1, max / Math.max(img.naturalWidth, img.naturalHeight));
      const c = document.createElement('canvas');
      c.width = Math.round(img.naturalWidth * r); c.height = Math.round(img.naturalHeight * r);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
      resolve(c.toDataURL('image/jpeg', 0.72));
    } catch { resolve(null); }
  });
}

function defaultFilters() { return { station: '', from: '', to: '', defect: '', status: '' }; }

function filteredHistory() {
  const f = S.filters;
  return S.history.filter((e) => {
    const d = dateKey(new Date(e.ts));
    if (f.station && e.station !== f.station) return false;
    if (f.from && d < f.from) return false;
    if (f.to && d > f.to) return false;
    if (f.status && finalStatus(e) !== f.status) return false;
    if (f.defect === '__any' && finalStatus(e) === 'OK') return false;
    if (f.defect && f.defect !== '__any' && !e.detections.some((x) => x.label === f.defect)) return false;
    return true;
  });
}

function renderHistory() {
  const sub = $('history-sub');
  if (sub) {
    sub.textContent = S.demo || S.staticBuild
      ? 'Inspecciones guardadas en este navegador (modo demo)'
      : 'Inspecciones guardadas en la base de datos SQLite del servidor (UI y API/curl)';
  }
  if (!S.filters) S.filters = defaultFilters();
  const f = S.filters;

  $('filter-station').innerHTML = [['', 'Todas'], ...STATIONS.map((s) => [s.code, s.code])]
    .map(([k, l]) => `<button data-fs="${k}" class="${f.station === k ? 'on' : ''}">${l}</button>`).join('');
  $('filter-from').value = f.from; $('filter-to').value = f.to;
  $('filter-defect').innerHTML = [['', 'Todos los defectos'], ['__any', 'Con algún defecto'], ...Object.entries(CLASSES).map(([k, v]) => [k, v.name])]
    .map(([k, l]) => `<option value="${k}" ${f.defect === k ? 'selected' : ''}>${l}</option>`).join('');
  $('filter-status').innerHTML = [['', 'Cualquier resultado'], ['OK', 'OK'], ['POR_REVISAR', 'Por revisar'], ['DEFECTO', 'Defecto']]
    .map(([k, l]) => `<option value="${k}" ${f.status === k ? 'selected' : ''}>${l}</option>`).join('');

  const rows = filteredHistory();
  const n = rows.length;
  const bad = rows.filter((e) => finalStatus(e) === 'DEFECTO').length;
  const pending = rows.filter((e) => e.status === 'POR_REVISAR' && !e.qa).length;
  const lat = rows.filter((e) => e.ms != null);
  const avgMs = lat.length ? lat.reduce((a, e) => a + e.ms, 0) / lat.length : null;

  $('history-kpis').innerHTML = `
    <div class="card card-pad kpi"><div class="n num">${n}</div><div class="l">inspecciones</div></div>
    <div class="card card-pad kpi"><div class="n num" style="color:var(--bad)">${n ? pct(bad / n) : '—'}</div><div class="l">con defecto</div></div>
    <div class="card card-pad kpi"><div class="n num" style="color:var(--rev)">${pending}</div><div class="l">por revisar sin confirmar</div></div>
    <div class="card card-pad kpi"><div class="n num">${avgMs != null ? Math.round(avgMs) + ' ms' : '—'}</div><div class="l">latencia media</div></div>`;

  const counts = {};
  rows.forEach((e) => new Set(e.detections.map((d) => d.label)).forEach((l) => { counts[l] = (counts[l] || 0) + 1; }));
  const top = Object.entries(counts).sort((a, b) => b[1] - a[1]);
  const max = top.length ? top[0][1] : 1;
  $('history-bars').innerHTML = `<div class="card-title" style="margin-bottom:6px">Piezas por tipo de defecto</div>` + (top.length
    ? top.map(([l, c]) => `<div class="row"><span><span class="dot" style="background:${cls(l).color}"></span>${esc(cls(l).name)}</span>
        <span class="bt"><i style="width:${(c / max) * 100}%;background:${cls(l).color}"></i></span><span class="num" style="text-align:right">${c}</span></div>`).join('')
    : '<p class="muted" style="margin:6px 0 0;font-size:13px">Sin defectos en el filtro actual.</p>');

  $('history-body').innerHTML = rows.length ? rows.map((e) => {
    const fs = finalStatus(e);
    return `<tr data-id="${e.id}">
      <td style="width:78px">${thumbHTML(e)}</td>
      <td class="num">${fmtDateTime(e.ts)}<span class="cell-sub">${esc(e.file)}</span></td>
      <td>${esc(e.station)}<span class="cell-sub">${esc(STATIONS.find((s) => s.code === e.station)?.name || '')}</span></td>
      <td><span class="pill ${STATUS[fs].css}">${STATUS[fs].label}</span>${e.qa && e.qa.status !== e.status ? `<span class="cell-sub">modelo: ${STATUS[e.status].label}</span>` : ''}</td>
      <td>${e.primary ? esc(cls(e.primary).name) : '<span class="faint">—</span>'}${e.detections.length > 1 ? `<span class="cell-sub">${e.detections.length} regiones</span>` : ''}</td>
      <td class="num">${pct(e.confidence, 0)}</td>
      <td>${e.qa ? `<span class="muted">${esc(e.qa.by)}</span><span class="cell-sub">${fmtTime(e.qa.ts)}</span>` : e.status === 'POR_REVISAR' ? '<span class="pill rev">Pendiente</span>' : '<span class="faint">—</span>'}</td>
    </tr>`;
  }).join('') : `<tr><td colspan="7" style="cursor:default"><div class="empty">
      <h3>${S.history.length ? 'No hay inspecciones con estos filtros' : 'Aún no hay inspecciones'}</h3>
      <p style="margin:0">${S.history.length ? 'Cambia o limpia los filtros.' : 'Cada pieza que analices en “Inspeccionar” aparece aquí.'}</p></div></td></tr>`;
}

function thumbHTML(e, big = false) {
  const style = big ? 'style="width:100%;height:auto;aspect-ratio:auto"' : '';
  if (!e.thumb) return `<div class="thumb" ${style}></div>`;
  return `<div class="thumb" ${style}><img src="${e.thumb}" alt="">${overlaySVG({ imageSize: e.imageSize, detections: e.detections }, { small: !big, labels: big })}</div>`;
}

$('filter-station').addEventListener('click', (e) => { const b = e.target.closest('[data-fs]'); if (b) { S.filters.station = b.dataset.fs; renderHistory(); } });
[['filter-from', 'from'], ['filter-to', 'to'], ['filter-defect', 'defect'], ['filter-status', 'status']].forEach(([id, k]) =>
  $(id).addEventListener('change', (e) => { S.filters[k] = e.target.value; renderHistory(); }));
$('filter-reset').addEventListener('click', () => { S.filters = defaultFilters(); renderHistory(); });
$('history-body').addEventListener('click', (e) => { const tr = e.target.closest('tr[data-id]'); if (tr) openHistoryDetail(tr.dataset.id); });

function openHistoryDetail(id) {
  const e = S.history.find((x) => x.id === id); if (!e) return;
  const fs = finalStatus(e);
  openModal(`
    <div class="modal-head"><span class="pill ${STATUS[fs].css}">${STATUS[fs].label}</span><b>${e.primary ? esc(cls(e.primary).name) : 'Sin defectos'}</b>
      <button class="btn sm x" data-close>Cerrar</button></div>
    <div class="modal-body modal-grid">
      <div style="background:#1c1f22;border-radius:12px;padding:12px;display:grid;place-items:center">${thumbHTML(e, true)}</div>
      <div>
        <dl class="kv-list">
          <dt>Archivo</dt><dd>${esc(e.file)}</dd>
          <dt>Fecha</dt><dd class="num">${fmtDateTime(e.ts)}</dd>
          <dt>Estación</dt><dd>${esc(e.station)}</dd>
          <dt>Resultado del modelo</dt><dd>${STATUS[e.status].label} · ${pct(e.confidence)}</dd>
          <dt>Revisión QA</dt><dd>${e.qa ? `${STATUS[e.qa.status].label} · ${esc(e.qa.by)} · ${fmtDateTime(e.qa.ts)}` : 'Sin revisar'}</dd>
          <dt>Latencia</dt><dd class="num">${e.ms != null ? Math.round(e.ms) + ' ms' : '—'}</dd>
          <dt>Modelo</dt><dd>${esc(e.model)}</dd>
          <dt>Usuario</dt><dd>${esc(e.user)}${e.demo ? ' (demo)' : e.source === 'api' ? ' (API / curl)' : ' (UI web)'}</dd>
        </dl>
        <div style="margin-top:14px">${e.detections.map((d) => `<div class="det-item"><span class="sw" style="background:${cls(d.label).color}"></span>
          <div class="nm">${esc(cls(d.label).name)}</div><span class="pill ${STATUS[d.status].css}">${STATUS[d.status].label}</span><span class="sc num">${Math.round(d.score * 100)}%</span></div>`).join('')}</div>
        <div class="qa ${e.qa ? 'done' : ''}" style="margin-top:14px"><p><b>Revisión de QA</b></p>
          <div class="btns"><button class="btn sm bad-outline" data-qa-h="DEFECTO">Es defecto</button><button class="btn sm ok-outline" data-qa-h="OK">Está OK</button></div></div>
      </div>
    </div>`);
  document.querySelectorAll('[data-qa-h]').forEach((b) => b.addEventListener('click', () => { setQA(id, b.dataset.qaH); openHistoryDetail(id); }));
}

$('history-export').addEventListener('click', () => {
  const rows = filteredHistory();
  if (!rows.length) { toast('No hay inspecciones para exportar.'); return; }
  const head = ['fecha', 'estacion', 'archivo', 'resultado_modelo', 'veredicto_api', 'defecto_principal', 'confianza', 'n_detecciones', 'clases', 'latencia_ms', 'revision_qa', 'revisado_por', 'usuario'];
  const q = (v) => `"${String(v ?? '').replace(/"/g, '""')}"`;
  const lines = rows.map((e) => [new Date(e.ts).toISOString(), e.station, e.file, e.status, e.verdict, e.primary || '', e.confidence?.toFixed(4),
    e.detections.length, [...new Set(e.detections.map((d) => d.label))].join('|'), e.ms != null ? Math.round(e.ms) : '',
    e.qa ? e.qa.status : '', e.qa ? e.qa.by : '', e.user].map(q).join(','));
  const csv = [head.join(','), ...lines].join('\n');
  if (S.staticBuild) { copyText(csv); return; }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['﻿' + csv], { type: 'text/csv;charset=utf-8' }));
  a.download = `visia_historial_${dateKey(new Date())}.csv`;
  document.body.appendChild(a); a.click(); a.remove();
});

$('history-refresh')?.addEventListener('click', async () => {
  await loadHistory();
  toast(S.demo ? 'Historial en modo demo actualizado' : 'Historial sincronizado desde SQLite');
});

$('history-clear').addEventListener('click', () => {
  if (!S.history.length) { toast('El historial ya está vacío.'); return; }
  const where = S.demo || S.staticBuild ? 'en este navegador' : 'en la base de datos SQLite del servidor';
  openModal(`<div class="modal-head"><b>Borrar historial</b></div>
    <div class="modal-body"><p style="margin-top:0">Se borrarán las ${S.history.length} inspecciones guardadas ${where}, incluidas las revisiones de QA. No se puede deshacer.</p>
    <div style="display:flex;gap:8px;justify-content:flex-end"><button class="btn sm" data-close>Cancelar</button><button class="btn sm primary" id="confirm-clear">Borrar</button></div></div>`, { narrow: true });
  $('confirm-clear').addEventListener('click', async () => {
    if (!S.demo && !S.staticBuild) {
      try { await apiFetch('/history', { method: 'DELETE', timeout: 10000 }); } catch { /* ignore */ }
    }
    S.history = [];
    saveHistory();
    closeModal();
    renderHistory();
    toast('Historial borrado');
  });
});

/* =====================================================================
 * 8. ESTACIONES
 * ===================================================================== */

$('stations-refresh')?.addEventListener('click', async () => {
  await loadHistory();
  renderStations();
  toast(S.demo ? 'Métricas en modo demo actualizadas' : 'Métricas de PC12 actualizadas desde SQLite');
});

function computeStationMetrics(stationCode) {
  const rows = S.history.filter((e) => (e.station || 'PC12') === stationCode);
  const total = rows.length;
  const okCount = rows.filter((e) => finalStatus(e) === 'OK').length;
  const revCount = rows.filter((e) => finalStatus(e) === 'POR_REVISAR').length;
  const badRows = rows.filter((e) => finalStatus(e) === 'DEFECTO');
  const badCount = badRows.length;
  const fpy = total ? okCount / total : null;

  const modelRevCount = rows.filter((e) => e.status === 'POR_REVISAR').length;
  const autoRate = total ? (total - modelRevCount) / total : null;

  const reviewed = rows.filter((e) => e.qa);
  const disagreed = reviewed.filter((e) => e.qa.status !== e.verdict);
  const disRate = reviewed.length ? disagreed.length / reviewed.length : null;
  const disAlert = disRate !== null && disRate > 0.1;

  const allDets = badRows.flatMap((e) => e.detections || []);
  const areas = allDets.map((d) => d.area ?? d.area_px).filter((a) => typeof a === 'number' && a > 0);
  const avgArea = areas.length ? Math.round(areas.reduce((s, a) => s + a, 0) / areas.length) : null;
  const regsPerBad = badCount ? allDets.length / badCount : null;

  const todayStr = dateKey(new Date());
  const todayCount = rows.filter((e) => dateKey(new Date(e.ts)) === todayStr).length;
  const confs = rows.map((e) => e.confidence).filter((c) => typeof c === 'number' && !isNaN(c));
  const avgConf = confs.length ? confs.reduce((s, c) => s + c, 0) / confs.length : null;
  const msList = rows.map((e) => e.ms).filter((m) => typeof m === 'number' && !isNaN(m)).sort((a, b) => a - b);
  const avgMs = msList.length ? Math.round(msList.reduce((s, m) => s + m, 0) / msList.length) : null;
  const p95Ms = msList.length ? Math.round(msList[Math.min(msList.length - 1, Math.ceil(msList.length * 0.95) - 1)]) : null;

  const defCounts = {};
  badRows.forEach((e) => {
    const labels = [...new Set((e.detections || []).map((d) => d.label).filter(Boolean))];
    if (!labels.length && e.primary) labels.push(e.primary);
    labels.forEach((l) => { defCounts[l] = (defCounts[l] || 0) + 1; });
  });
  const defList = Object.entries(defCounts).sort((a, b) => b[1] - a[1]);
  return {
    rows, total, okCount, revCount, badCount, fpy, modelRevCount, autoRate,
    reviewed, disagreed, disRate, disAlert, avgArea, regsPerBad,
    todayCount, avgConf, avgMs, p95Ms, defList, topDef: defList[0] || null,
  };
}

function donutSVG(ok, rev, bad, size = 132, stroke = 16, centerTop = '', centerSub = '') {
  const total = ok + rev + bad;
  const r = (size - stroke) / 2;
  const cx = size / 2, cy = size / 2;
  const C = 2 * Math.PI * r;
  let segs = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="#eceae4" stroke-width="${stroke}"/>`;
  if (total > 0) {
    let offset = 0;
    const parts = [
      { v: ok, c: '#1b8a4b', n: 'OK' },
      { v: rev, c: '#d98a0b', n: 'Por revisar' },
      { v: bad, c: '#cc362b', n: 'Defecto' },
    ];
    parts.forEach((p) => {
      if (!p.v) return;
      const len = (p.v / total) * C;
      segs += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${p.c}" stroke-width="${stroke}"
        stroke-dasharray="${len.toFixed(2)} ${(C - len).toFixed(2)}" stroke-dashoffset="${(-offset).toFixed(2)}"
        transform="rotate(-90 ${cx} ${cy})"><title>${p.n}: ${p.v} (${Math.round((p.v / total) * 100)}%)</title></circle>`;
      offset += len;
    });
  }
  const f1 = Math.round(size * 0.17);
  const f2 = Math.round(size * 0.095);
  return `<svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}" style="flex:none">
    ${segs}
    <text x="${cx}" y="${centerSub ? cy - f2 * 0.2 : cy + f1 * 0.35}" text-anchor="middle" font-size="${f1}" font-weight="700" fill="#1b1d1f" font-family="Inter,system-ui,sans-serif">${esc(centerTop)}</text>
    ${centerSub ? `<text x="${cx}" y="${cy + f2 * 1.45}" text-anchor="middle" font-size="${f2}" fill="#6c7278" font-family="Inter,system-ui,sans-serif">${esc(centerSub)}</text>` : ''}
  </svg>`;
}

function confidenceTrendSVG(rows) {
  const pts = [...rows].slice(0, 25).reverse();
  if (!pts.length) return '<p class="muted" style="margin:0;font-size:12.5px">Sin inspecciones aún.</p>';
  const W = 420, H = 175, padL = 34, padR = 14, padT = 14, padB = 24;
  const cw = W - padL - padR, ch = H - padT - padB;
  const xOf = (i) => padL + (pts.length === 1 ? cw / 2 : (i / (pts.length - 1)) * cw);
  const yOf = (v) => padT + (1 - Math.max(0, Math.min(1, v))) * ch;

  const y35 = yOf(0.35), y12 = yOf(0.12);
  let grid = [0, 0.5, 1].map((v) => {
    const y = yOf(v);
    return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#eceae4" stroke-width="1"/>
      <text x="${padL - 6}" y="${y + 3.5}" text-anchor="end" font-size="10" fill="#8b9096">${Math.round(v * 100)}%</text>`;
  }).join('');

  const refs = `
    <line x1="${padL}" y1="${y35}" x2="${W - padR}" y2="${y35}" stroke="#cc362b" stroke-width="1" stroke-dasharray="4 3" opacity=".7"/>
    <text x="${W - padR}" y="${y35 - 3}" text-anchor="end" font-size="9.5" fill="#cc362b">Defecto 35%</text>
    <line x1="${padL}" y1="${y12}" x2="${W - padR}" y2="${y12}" stroke="#d98a0b" stroke-width="1" stroke-dasharray="4 3" opacity=".8"/>
    <text x="${W - padR}" y="${y12 - 3}" text-anchor="end" font-size="9.5" fill="#b87206">Revisión 12%</text>`;

  const poly = pts.map((e, i) => `${xOf(i).toFixed(1)},${yOf(e.confidence ?? 0).toFixed(1)}`).join(' ');
  const dots = pts.map((e, i) => {
    const fs = finalStatus(e);
    const col = fs === 'OK' ? '#1b8a4b' : fs === 'POR_REVISAR' ? '#d98a0b' : '#cc362b';
    const x = xOf(i), y = yOf(e.confidence ?? 0);
    return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.2" fill="${col}" stroke="#fff" stroke-width="1.5">
      <title>#${i + 1} · ${esc(e.file)} · ${STATUS[fs].label} · ${pct(e.confidence)} · ${fmtDateTime(e.ts)}</title></circle>`;
  }).join('');

  const xLabs = `<text x="${padL}" y="${H - 6}" font-size="10" fill="#8b9096">Más antigua</text>
    <text x="${W - padR}" y="${H - 6}" text-anchor="end" font-size="10" fill="#8b9096">Última (${pts.length})</text>`;

  return `<svg class="svg-chart" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">
    ${grid}${refs}
    ${pts.length > 1 ? `<polyline fill="none" stroke="#475569" stroke-width="1.8" points="${poly}" opacity=".75"/>` : ''}
    ${dots}${xLabs}
  </svg>`;
}

function latencyBarsSVG(rows) {
  const pts = [...rows].filter((e) => typeof e.ms === 'number' && !isNaN(e.ms)).slice(0, 20).reverse();
  if (!pts.length) return '<p class="muted" style="margin:0;font-size:12.5px">Sin mediciones de latencia.</p>';
  const W = 420, H = 175, padL = 40, padR = 12, padT = 14, padB = 24;
  const cw = W - padL - padR, ch = H - padT - padB;
  const maxVal = Math.max(600, ...pts.map((e) => e.ms)) * 1.1;
  const yOf = (v) => padT + (1 - v / maxVal) * ch;

  const y500 = yOf(500);
  const grid = [0, Math.round(maxVal / 2), Math.round(maxVal)].map((v) => {
    const y = yOf(v);
    return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#eceae4" stroke-width="1"/>
      <text x="${padL - 5}" y="${y + 3.5}" text-anchor="end" font-size="10" fill="#8b9096">${v}</text>`;
  }).join('');

  const gap = 4;
  const bw = Math.max(6, Math.min(24, (cw - gap * (pts.length - 1)) / pts.length));
  const totalW = bw * pts.length + gap * (pts.length - 1);
  const startX = padL + Math.max(0, (cw - totalW) / 2);

  const bars = pts.map((e, i) => {
    const x = startX + i * (bw + gap);
    const y = yOf(e.ms);
    const h = Math.max(2, padT + ch - y);
    const col = e.ms < 500 ? '#1b8a4b' : '#d98a0b';
    return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${col}" opacity=".88">
      <title>${esc(e.file)} · ${Math.round(e.ms)} ms · ${fmtDateTime(e.ts)}</title></rect>`;
  }).join('');

  const ref500 = `<line x1="${padL}" y1="${y500}" x2="${W - padR}" y2="${y500}" stroke="#cc362b" stroke-width="1.2" stroke-dasharray="4 3"/>
    <text x="${W - padR}" y="${y500 - 3}" text-anchor="end" font-size="9.5" fill="#cc362b">Meta 500 ms</text>`;

  const xLabs = `<text x="${padL}" y="${H - 6}" font-size="10" fill="#8b9096">ms · últimas ${pts.length} inspecciones</text>
    <text x="${W - padR}" y="${H - 6}" text-anchor="end" font-size="10" fill="#8b9096">Verde &lt;500 · Ámbar ≥500</text>`;

  return `<svg class="svg-chart" viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">
    ${grid}${bars}${ref500}${xLabs}
  </svg>`;
}

function stationLiveMetricsHTML(stationCode) {
  const m = computeStationMetrics(stationCode);
  if (!m.total) {
    return `<button type="button" class="st-live" data-open-dash="${esc(stationCode)}">
      <div class="st-live-head"><span>Tablero en vivo (${S.demo ? 'demo' : 'SQLite'})</span><span class="pill neutral">Sin datos</span></div>
      <p class="muted" style="margin:0;font-size:12.5px">Ejecuta inspecciones en <b>Inspeccionar</b> o por <code>curl</code> para ver las gráficas de PC12.</p>
      <div class="st-cta"><span>Abrir gráficas de la estación</span><span>Ver →</span></div>
    </button>`;
  }

  const fpyCls = m.fpy >= 0.85 ? 'ok' : m.fpy >= 0.6 ? 'rev' : 'bad';
  const topName = m.topDef ? cls(m.topDef[0]).name : 'Ninguno';
  return `<button type="button" class="st-live" data-open-dash="${esc(stationCode)}" title="Clic para abrir el tablero con gráficas en vivo">
    <div class="st-live-head">
      <span>KPIs en vivo (${S.demo ? 'demo' : 'SQLite'})</span>
      <span class="pill ${m.disAlert ? 'bad' : 'ok'}">${m.disAlert ? 'Alerta MLOps >10%' : `${m.todayCount} hoy · ${m.total} total`}</span>
    </div>
    <div class="st-mini-row">
      ${donutSVG(m.okCount, m.revCount, m.badCount, 68, 9, pct(m.fpy, 0), 'FPY')}
      <div class="st-mini-stats">
        <div class="st-mini-stat ${fpyCls}"><div class="k">OK / Defecto</div><div class="v num">${m.okCount} / ${m.badCount}</div></div>
        <div class="st-mini-stat"><div class="k">Automatización</div><div class="v num">${pct(m.autoRate, 0)}</div></div>
        <div class="st-mini-stat"><div class="k">Latencia media</div><div class="v num">${m.avgMs != null ? m.avgMs + ' ms' : '—'}</div></div>
        <div class="st-mini-stat"><div class="k">Falla líder</div><div class="v" style="font-size:12.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(topName)}</div></div>
      </div>
    </div>
    <div class="st-cta"><span>Ver tablero completo y 4 gráficas</span><span>Abrir →</span></div>
  </button>`;
}

function openStationDashboard(stationCode) {
  const st = STATIONS.find((x) => x.code === stationCode);
  const m = computeStationMetrics(stationCode);
  const fpyCls = m.fpy == null ? '' : m.fpy >= 0.85 ? 'ok' : m.fpy >= 0.6 ? 'rev' : 'bad';
  const autoCls = m.autoRate == null ? '' : m.autoRate >= 0.8 ? 'ok' : m.autoRate >= 0.65 ? 'rev' : 'bad';
  const disCls = m.disRate === null ? '' : m.disAlert ? 'bad' : 'ok';
  const latCls = m.p95Ms != null ? (m.p95Ms < 500 ? 'ok' : 'rev') : '';

  const paretoRows = m.defList.length ? m.defList.map(([lbl, cnt]) => {
    const info = cls(lbl);
    const share = m.badCount ? Math.round((cnt / m.badCount) * 100) : 0;
    return `<div class="pareto-row">
      <div class="top"><span><span class="dot" style="display:inline-block;width:9px;height:9px;border-radius:3px;background:${info.color};margin-right:6px"></span><b>${esc(info.name)}</b></span>
        <span class="num">${cnt} pieza${cnt === 1 ? '' : 's'} (${share}%)</span></div>
      <div class="track"><i style="width:${share}%;background:${info.color}"></i></div>
    </div>`;
  }).join('') : '<p class="muted" style="margin:6px 0 0;font-size:13px">Sin defectos registrados todavía.</p>';

  let actionBanner;
  if (m.topDef) {
    const info = cls(m.topDef[0]);
    const share = m.badCount ? Math.round((m.topDef[1] / m.badCount) * 100) : 0;
    actionBanner = `<div class="st-action bad">
      <b>Acción recomendada en máquina · Falla líder: ${esc(info.name)} (${share}% de rechazos)</b>
      <span>${esc(info.action || 'Revisar parámetros del proceso en estación.')}</span>
    </div>`;
  } else if (m.total > 0) {
    actionBanner = `<div class="st-action ok">
      <b>Operación dentro de tolerancia en ${esc(stationCode)}</b>
      <span>Todas las piezas registradas (${m.okCount}) fueron aprobadas como OK.</span>
    </div>`;
  } else {
    actionBanner = `<div class="st-action"><b>Sin datos aún</b><span>Inspecciona una imagen en la UI o mediante <code>curl</code> para poblar las gráficas.</span></div>`;
  }

  openModal(`
    <div class="modal-head">
      <span class="pill ok">${esc(stationCode)}</span>
      <b>Tablero operativo · ${esc(st?.name || stationCode)} (${m.total} inspecciones en ${S.demo ? 'demo' : 'SQLite'})</b>
      <span style="flex:1"></span>
      <button class="btn sm" id="dash-refresh">Actualizar</button>
      <button class="btn sm x" data-close>Cerrar</button>
    </div>
    <div class="modal-body">
      <div class="dash-kpis">
        <div class="st-kpi ${fpyCls}"><div class="k">FPY (aprobación a la 1.ª)</div><div class="v num">${pct(m.fpy)}</div><div class="s num">${m.okCount} OK · ${m.badCount} defecto</div></div>
        <div class="st-kpi ${autoCls}"><div class="k">Tasa de automatización IA</div><div class="v num">${pct(m.autoRate)}</div><div class="s num">${m.modelRevCount} enviadas a Por revisar</div></div>
        <div class="st-kpi ${disCls}"><div class="k">Desacuerdo IA vs QA (MLOps)</div><div class="v num">${m.disRate !== null ? pct(m.disRate) : '—'}</div><div class="s num">${m.reviewed.length ? `${m.disagreed.length}/${m.reviewed.length} revisadas${m.disAlert ? ' · ¡Alerta >10%!' : ' · estable'}` : 'Sin revisiones QA aún'}</div></div>
        <div class="st-kpi"><div class="k">Severidad media (-seg)</div><div class="v num">${m.avgArea != null ? m.avgArea.toLocaleString('es') + ' px' : '—'}</div><div class="s num">${m.regsPerBad != null ? `${m.regsPerBad.toFixed(1)} regiones / pieza mala` : 'Sin rechazos'}</div></div>
        <div class="st-kpi"><div class="k">Confianza media · Hoy</div><div class="v num">${pct(m.avgConf)}</div><div class="s num">${m.todayCount} hoy · ${m.total} acumuladas</div></div>
        <div class="st-kpi ${latCls}"><div class="k">Latencia P95 / Media</div><div class="v num">${m.p95Ms != null ? m.p95Ms + ' ms' : '—'}</div><div class="s num">${m.avgMs != null ? `Media ${m.avgMs} ms · meta <500 ms` : '—'}</div></div>
      </div>

      ${actionBanner}

      <div class="dash-charts">
        <div class="chart-card">
          <h4>Distribución de veredictos (FPY)</h4>
          <p class="sub">Proporción final de piezas aprobadas, en revisión y rechazadas</p>
          <div class="donut-wrap">
            ${donutSVG(m.okCount, m.revCount, m.badCount, 136, 18, m.total ? pct(m.fpy, 0) : '—', 'FPY OK')}
            <div class="donut-leg">
              <div class="item"><span class="dot" style="background:#1b8a4b"></span><span>OK (aprobadas)</span><span class="val num">${m.okCount}</span></div>
              <div class="item"><span class="dot" style="background:#d98a0b"></span><span>Por revisar</span><span class="val num">${m.revCount}</span></div>
              <div class="item"><span class="dot" style="background:#cc362b"></span><span>Defecto (rechazadas)</span><span class="val num">${m.badCount}</span></div>
            </div>
          </div>
        </div>

        <div class="chart-card">
          <h4>Pareto de defectos en ${esc(stationCode)}</h4>
          <p class="sub">Frecuencia por clase detectada para priorizar ajustes en planta</p>
          ${paretoRows}
        </div>

        <div class="chart-card">
          <h4>Tendencia de confianza por inspección</h4>
          <p class="sub">Monitoreo de deriva (drift) frente a los umbrales 0.12 y 0.35</p>
          ${confidenceTrendSVG(m.rows)}
        </div>

        <div class="chart-card">
          <h4>Latencia de inferencia por pieza (ms)</h4>
          <p class="sub">Tiempo de respuesta ONNX frente a la meta operativa de 500 ms</p>
          ${latencyBarsSVG(m.rows)}
        </div>
      </div>
    </div>`, { wide: true });

  $('dash-refresh')?.addEventListener('click', async () => {
    await loadHistory();
    openStationDashboard(stationCode);
    toast('Gráficas actualizadas desde SQLite');
  });
}

$('stations-grid').addEventListener('click', (e) => {
  const btn = e.target.closest('[data-open-dash]');
  if (btn) openStationDashboard(btn.dataset.openDash);
});

function renderStations() {
  const steps = [
    ['Captura', 'Cámara cenital en cabina o tablet de QA'],
    ['Envío', 'POST /predict por el túnel HTTPS con Basic Auth'],
    ['Inferencia', `${MODEL_FACTS.name} en ONNX dentro de Docker`],
    ['Veredicto', 'OK, Por revisar o Defecto con máscara en pantalla'],
    ['Registro', 'SQLite persistente + revisión QA para reentrenar'],
  ];
  $('flow').innerHTML = steps.map(([t, d], i) => `<div class="step"><div class="n">${i + 1}</div><b>${t}</b><span>${d}</span></div>`).join('');

  $('stations-grid').innerHTML = STATIONS.map((s) => {
    const counts = s.points.reduce((a, p) => ((a[p.how] = (a[p.how] || 0) + 1), a), {});
    const liveBlock = s.active ? stationLiveMetricsHTML(s.code) : '';
    return `<div class="card card-pad station ${s.active ? 'active' : ''}">
      <div class="station-head"><h3>${s.name}</h3><span class="code">${s.code}</span>
        ${s.active ? '<span class="pill ok">Conectada</span>' : '<span class="pill neutral">Planificada</span>'}</div>
      <p class="desc">${esc(s.desc)}</p>
      ${liveBlock}
      ${s.points.map((p) => `<div class="point"><div class="nm">${esc(p.name)}<small>${esc(p.note)}</small></div><span class="how ${HOW[p.how][0]}">${HOW[p.how][1]}</span></div>`).join('')}
      <p class="faint" style="font-size:12px;margin:10px 0 0">${Object.entries(counts).map(([k, n]) => `${n} ${HOW[k][1].toLowerCase()}`).join(' · ')}</p>
    </div>`;
  }).join('');

  $('stations-note').innerHTML = '<b>Desfase de cacha</b> aparece en Montaje (PC10) e Inyectado (PC12). Ambas estaciones usan la misma clase <code>desfase</code>, así el historial compara la misma falla en las dos líneas. Para sumar PC08 y PC10 basta con desplegar su modelo detrás del mismo contrato <code>/predict</code>; esta interfaz ya las contempla.';
}

/* =====================================================================
 * 9. MODELO Y SERVICIO
 * ===================================================================== */

$('model-refresh').addEventListener('click', async () => {
  if (S.demo) { toast('En modo demo no hay servicio que consultar.'); return; }
  await checkHealth();
  try { const r = await apiFetch('/info', { timeout: 8000 }); if (r.ok) S.info = await r.json(); } catch { /* se muestra el estado de /health */ }
  renderModel();
  toast('Estado actualizado');
});

function renderModel() {
  const info = S.info || {};
  const healthPill = S.demo ? '<span class="pill neutral">Modo demo</span>'
    : S.health === 'up' ? '<span class="pill ok">En línea</span>'
    : S.health === 'down' ? '<span class="pill bad">Sin respuesta</span>' : '<span class="pill neutral">Verificando</span>';

  $('service-card').innerHTML = `<div class="card-title">Servicio de inferencia <span class="right">${healthPill}</span></div>
    <dl class="kv-list">
      <dt>URL</dt><dd>${S.demo ? '<span class="faint">sin conexión</span>' : esc(S.base)}</dd>
      <dt>Equipo</dt><dd>${esc(info.equipo || 'Camisas')}</dd>
      <dt>Estación</dt><dd>${esc(info.estacion || 'PC12')} · ${esc(info.estacion_nombre || 'Inyectado')}</dd>
      <dt>Versión</dt><dd>${esc(info.version || '—')}</dd>
      <dt>Modo</dt><dd>${esc(info.modo || 'c')} · detección, clasificación y localización</dd>
      <dt>Modelo</dt><dd>${esc(info.modelo || `${MODEL_FACTS.name} · ${MODEL_FACTS.file} · imgsz ${MODEL_FACTS.imgsz}`)}</dd>
      <dt>“Por revisar” en la API</dt><dd>verdict = <code>${esc(info.por_revisar_como || 'DEFECTO')}</code> (la pieza no se aprueba sola)</dd>
      <dt>Consultado</dt><dd class="num">${info.timestamp ? fmtDateTime(info.timestamp) : '—'}</dd>
    </dl>`;

  const base = S.demo || !S.base ? 'https://<url-del-tunel>' : S.base;
  const cred = `${S.demo ? 'usuario' : S.user}:<contraseña>`;
  const eps = [
    ['GET', '/health', 'Sin autenticación. Responde {"status": "ok"}.', `curl -i ${base}/health`],
    ['GET', '/info', 'Basic Auth. Sin credenciales responde 401.', `curl -i -u ${cred} ${base}/info`],
    ['POST', '/predict', 'Basic Auth. Imagen en multipart, campo file (guarda en SQLite).', `curl -i -u ${cred} -F "file=@pruebas/IMG_2870.jpeg" ${base}/predict`],
    ['GET', '/history', 'Basic Auth. Historial persistente en SQLite (UI + curl).', `curl -i -u ${cred} ${base}/history`],
  ];
  $('endpoints-card').innerHTML = `<div class="card-title">Endpoints</div>` + eps.map(([m, path, d, cmd]) => `
    <div class="endpoint"><div class="top"><span class="method ${m === 'POST' ? 'post' : ''}">${m}</span><code class="path">${path}</code><span class="muted">${d}</span></div>
      <div class="cmd"><code>${esc(cmd)}</code><button data-copy="${esc(cmd)}">Copiar</button></div></div>`).join('');
  $('endpoints-card').querySelectorAll('[data-copy]').forEach((b) => b.addEventListener('click', () => copyText(b.dataset.copy)));

  const m = MODEL_FACTS;
  $('metrics-card').innerHTML = `<div class="card-title">Desempeño del modelo</div>
    <p class="muted" style="margin:0 0 12px;font-size:13px">${m.name} a ${m.imgsz}×${m.imgsz}, entrenado con ${m.dataset.total} fotos (${m.dataset.train} train · ${m.dataset.val} val · ${m.dataset.test} test).</p>
    <table class="mini"><thead><tr><th>Conjunto</th><th>Box mAP50</th><th>Mask mAP50</th><th>Precisión box / mask</th></tr></thead><tbody>
      ${m.splits.map((s) => `<tr><td>${s.split} <span class="faint">(${s.n})</span></td><td class="num">${s.boxMap50.toFixed(3)}</td><td class="num">${s.maskMap50.toFixed(3)}</td><td class="num">${s.precision}</td></tr>`).join('')}
    </tbody></table>
    <p class="muted" style="margin:12px 0 0;font-size:13px">Latencia por imagen: <b class="num">${m.latency.cpu} ms</b> en CPU (ONNX, i5) y <b class="num">${m.latency.gpu} ms</b> en GPU (RTX 3050 Ti).</p>`;

  $('thresholds-card').innerHTML = `<div class="card-title">Umbrales y errores en prueba</div>
    <p class="muted" style="margin:0 0 12px;font-size:13px">87 fotos de prueba (48 OK y 39 con defecto). Más umbral, menos piezas buenas rechazadas pero más defectos que se escapan.</p>
    <table class="mini"><thead><tr><th>Umbral</th><th>OK rechazadas</th><th>Defectos no vistos</th><th>Captura</th></tr></thead><tbody>
      ${m.thresholdTable.map((t) => `<tr class="${t.note ? 'hl' : ''}"><td class="num">≥ ${t.conf.toFixed(2)}${t.note ? `<span class="cell-sub">${t.note}</span>` : ''}</td><td class="num">${t.fpr}</td><td class="num">${t.fnr}</td><td class="num">${t.capture}</td></tr>`).join('')}
    </tbody></table>`;

  $('limits-card').innerHTML = `<div class="card-title">Limitaciones conocidas</div>
    <ul class="plain">
      <li>Es un demo: fotos de celular sin iluminación controlada ni posición fija. En prueba el mAP50 baja de 0.67 a 0.43.</li>
      <li>Con el umbral de defecto (0.35) se escapa cerca de 4 de cada 10 defectos. Por eso existe “Por revisar”: con 0.12 se captura el 82%.</li>
      <li>No mide dimensiones: no hay referencia de escala px→mm. Se mantiene el calibrador.</li>
      <li>En CPU tarda unos 330 ms por foto: suficiente para una cabina de QA, no para inspección continua en banda.</li>
      <li>El historial se persiste en una base de datos SQLite local (<code>data/visia_history.db</code>) compartida entre la interfaz y los comandos <code>curl</code>; en planta se migraría a PostgreSQL.</li>
    </ul>`;
}

/* =====================================================================
 * 10. ARRANQUE
 * ===================================================================== */

$('logout').addEventListener('click', logout);
setupLogin();
restoreSession().then((ok) => { if (!ok) $('login').classList.remove('hidden'); });
