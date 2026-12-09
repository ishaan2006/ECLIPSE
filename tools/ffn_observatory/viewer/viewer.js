// FFN Observatory Explore page (activation viewer). Read-only: every number comes from the local JSON API.
// Count fields arrive as decimal strings (exact integers). Rates and moments arrive as numbers or null.
// null means "unavailable" (not captured) or "unobserved" (no opportunities). It is never shown as 0.
// The 2D heatmap and table never depend on the 3D module: if three.js or WebGL is missing, they still work.
// The markup is static in index.html (inside #page-root), so the page works the moment the shell loads.

const THREE_MODULE_URL = 'https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js';
const UNOBSERVED_GRAY = '#626a67';

/** @type {any} three.js module, loaded once for the whole session on first mount */
let THREE = null;

// Pristine copy of the Explore markup from index.html, taken when this module loads. app.js imports this module at
// startup, so the copy is taken before any route can replace #page-root. Every mount clones from this copy.
const pristineExploreMarkup = /** @type {Element | null} */ (document.querySelector('#page-root .explore-page'))?.cloneNode(true) ?? null;

// A bank with zero bank opportunities was never observed. Its zero counts mean "no data", not "no activations".
function bankIsUnobserved(bank) {
  return bank.bank_opportunities === '0';
}

// Numeric value of the selected metric for one neuron, or null when unavailable or unobserved.
function metricValue(bank, neuron, metricKey) {
  if (bankIsUnobserved(bank)) return null;
  const raw = neuron[metricKey];
  if (raw === null || raw === undefined) return null;
  const numeric = Number(raw);
  return Number.isFinite(numeric) ? numeric : null;
}

// High-contrast, distinguishable 5-stop thermal gradient for 3D and 2D:
// 0.00: Deep cool teal (#123e47)
// 0.25: Vivid cyan / sky blue (#0ea5e9)
// 0.50: Bright acid lime (#a3e635)
// 0.75: Vibrant amber orange (#f59e0b)
// 1.00: Blazing electric scarlet (#ff2255)
function getNeuronColor(fraction) {
  const f = Math.max(0, Math.min(1, fraction));
  if (f < 0.25) {
    const t = f / 0.25;
    return new THREE.Color(0x123e47).lerp(new THREE.Color(0x0ea5e9), t);
  } else if (f < 0.5) {
    const t = (f - 0.25) / 0.25;
    return new THREE.Color(0x0ea5e9).lerp(new THREE.Color(0xa3e635), t);
  } else if (f < 0.75) {
    const t = (f - 0.5) / 0.25;
    return new THREE.Color(0xa3e635).lerp(new THREE.Color(0xf59e0b), t);
  } else {
    const t = (f - 0.75) / 0.25;
    return new THREE.Color(0xf59e0b).lerp(new THREE.Color(0xff2255), t);
  }
}

function getNeuronColorStyle(fraction) {
  const f = Math.max(0, Math.min(1, fraction));
  let r;
  let g;
  let b;
  if (f < 0.25) {
    const t = f / 0.25;
    r = 18 + (14 - 18) * t;
    g = 62 + (165 - 62) * t;
    b = 71 + (233 - 71) * t;
  } else if (f < 0.5) {
    const t = (f - 0.25) / 0.25;
    r = 14 + (163 - 14) * t;
    g = 165 + (230 - 165) * t;
    b = 233 + (53 - 233) * t;
  } else if (f < 0.75) {
    const t = (f - 0.5) / 0.25;
    r = 163 + (245 - 163) * t;
    g = 230 + (158 - 230) * t;
    b = 53 + (11 - 53) * t;
  } else {
    const t = (f - 0.75) / 0.25;
    r = 245 + (255 - 245) * t;
    g = 158 + (34 - 158) * t;
    b = 11 + (85 - 11) * t;
  }
  return `rgb(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)})`;
}

function displayRate(value) {
  if (value === null || value === undefined) return 'unobserved';
  return `${(Number(value) * 100).toFixed(4)}%`;
}

// Table cell text. Unobserved banks show "unobserved" for every measured field; other nulls show "unavailable".
function displayField(bank, neuron, field) {
  if (bankIsUnobserved(bank)) return 'unobserved';
  if (field === 'conditional_rate' || field === 'global_rate') return displayRate(neuron[field]);
  const value = neuron[field];
  return value === null || value === undefined ? 'unavailable' : String(value);
}

// Compare two API values exactly: integer strings compare as BigInt, everything else as numbers.
function compareApiValues(left, right) {
  const integerPattern = /^-?\d+$/;
  if (typeof left === 'string' && typeof right === 'string' && integerPattern.test(left) && integerPattern.test(right)) {
    const difference = BigInt(left) - BigInt(right);
    return difference < 0n ? -1 : difference > 0n ? 1 : 0;
  }
  return Number(left) - Number(right);
}

function passesFilter(neuron, bank, filterMode) {
  if (filterMode === 'all') return true;
  if (bankIsUnobserved(bank)) return false;
  if (filterMode === 'activated') return Number(neuron.activation_count) > 0;
  if (filterMode === 'not-activated') return neuron.activation_count === '0';
  return true;
}

function sortedEntries(bank, sortKey) {
  return bank.neurons
    .map((neuron, index) => ({ neuron, index, bank }))
    .sort((a, b) => {
      const left = a.neuron[sortKey];
      const right = b.neuron[sortKey];
      const leftMissing = left === null || left === undefined;
      const rightMissing = right === null || right === undefined;
      if (leftMissing || rightMissing) {
        if (leftMissing && rightMissing) return a.index - b.index;
        return leftMissing ? 1 : -1;
      }
      const comparison = compareApiValues(left, right);
      if (comparison === 0) return a.index - b.index;
      if (sortKey === 'neuron_index') return comparison;
      return -comparison;
    });
}

class CameraNavigation {
  constructor(cameraObject, element, target) {
    this.camera = cameraObject;
    this.element = element;
    this.target = target;
    this.spherical = new THREE.Spherical(24, 0.72, 0.82);
    this.pointer = null;
    element.addEventListener('pointerdown', (event) => {
      this.pointer = { x: event.clientX, y: event.clientY };
      element.setPointerCapture(event.pointerId);
    });
    element.addEventListener('pointerup', () => { this.pointer = null; });
    element.addEventListener('pointermove', (event) => {
      if (!this.pointer) return;
      const dx = event.clientX - this.pointer.x;
      const dy = event.clientY - this.pointer.y;
      if (event.buttons & 2 || event.shiftKey) {
        this.target.add(new THREE.Vector3(-dx * 0.018, dy * 0.018, 0).applyQuaternion(this.camera.quaternion));
      } else {
        this.spherical.theta -= dx * 0.008;
        this.spherical.phi = THREE.MathUtils.clamp(this.spherical.phi + dy * 0.008, 0.12, Math.PI - 0.12);
      }
      this.pointer = { x: event.clientX, y: event.clientY };
      this.update();
    });
    element.addEventListener('contextmenu', (event) => event.preventDefault());
    element.addEventListener('wheel', (event) => {
      this.spherical.radius = THREE.MathUtils.clamp(this.spherical.radius * (event.deltaY > 0 ? 1.1 : 0.9), 5, 100);
      this.update();
    }, { passive: true });
    this.update();
  }

  update() {
    this.camera.position.copy(this.target).add(new THREE.Vector3().setFromSpherical(this.spherical));
    this.camera.lookAt(this.target);
  }

  reset() {
    this.target.set(0, 0, 0);
    this.spherical.set(24, 0.72, 0.82);
    this.update();
  }
}

async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  return response.json();
}

/**
 * Mounts the Explore page into container. Returns the unmount function, which stops the render loop, the
 * playback timer, the resize observer and the keyboard shortcut listener.
 * @param {HTMLElement} container
 * @param {unknown} context PageContext from the shell (not needed by Explore, which reads only the read-only API)
 * @returns {Promise<() => void>}
 */
export async function mountExplorePage(container, context) {
  if (pristineExploreMarkup === null) {
    throw new Error('The Explore markup (.explore-page inside #page-root) is missing from index.html; the page shell is incomplete.');
  }
  container.replaceChildren(pristineExploreMarkup.cloneNode(true));

  // Untyped DOM lookup inside this page: each id is pinned by the HTML and the browser tests.
  /** @type {(id: string) => any} */
  const $ = (id) => container.querySelector(`#${id}`);
  const runSelect = $('run-select');
  const layerSelect = $('layer-select');
  const bankSelect = $('bank-select');
  const heatmapScale = $('heatmap-scale');
  const sortSelect = $('sort-select');
  const filterSelect = $('neuron-filter');
  const canvas = $('scene');
  const tooltip = $('tooltip');

  let mountIsActive = true;
  let renderer = null;
  let scene = null;
  let camera = null;
  let navigation = null;
  let bars = null;
  let entries = [];          // rows of the bank drawn in 3D, indexed by instanceId
  let currentBank = null;    // last successfully loaded bank payload
  let runDetails = null;     // last successfully loaded run payload
  let animationFrameId = 0;
  let resizeObserver = null;

  const metricName = () => heatmapScale.value;

  // Loads three.js on demand. Any failure (CDN unreachable, WebGL missing) leaves the 2D views working.
  async function initialize3d() {
    try {
      if (THREE === null) THREE = await import(THREE_MODULE_URL);
      if (!mountIsActive) return false;
      renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      renderer.setClearColor(0x151b1a);
      scene = new THREE.Scene();
      camera = new THREE.PerspectiveCamera(38, 1, 0.1, 200);
      navigation = new CameraNavigation(camera, canvas, new THREE.Vector3());
      scene.add(new THREE.HemisphereLight(0xe4f3d0, 0x26342e, 2));
      const key = new THREE.DirectionalLight(0xffffff, 2.4);
      key.position.set(10, 20, 10);
      scene.add(key);
      scene.add(new THREE.GridHelper(20, 20, 0x46534d, 0x28332e));
      resizeObserver = new ResizeObserver(() => {
        const rect = canvas.getBoundingClientRect();
        if (rect.width && rect.height) {
          renderer.setSize(rect.width, rect.height, false);
          camera.aspect = rect.width / rect.height;
          camera.updateProjectionMatrix();
        }
      });
      resizeObserver.observe(canvas);
      canvas.addEventListener('pointermove', onHover);
      canvas.addEventListener('click', onClick);
      $('reset-camera').addEventListener('click', () => navigation?.reset());
      animate();
      document.body.dataset.threeState = 'ready';
      /** @type {any} */ (window).__observatory = { get camera() { return camera; }, get navigation() { return navigation; }, get currentBank() { return currentBank; } };
      return true;
    } catch (error) {
      renderer = null;
      document.body.dataset.threeState = 'fallback';
      canvas.hidden = true;
      $('reset-camera').disabled = true;
      const note = $('webgl-note');
      note.textContent = `3D view disabled (WebGL unavailable: ${error.message}). The heatmap and accessible table show the same data.`;
      note.hidden = false;
      return false;
    }
  }

  function animate() {
    if (!mountIsActive || !renderer) return;
    animationFrameId = requestAnimationFrame(animate);
    renderer.render(scene, camera);
  }

  function renderHeatmap(bank) {
    const heatmap = $('heatmap');
    const context2d = heatmap.getContext('2d');
    const devicePixelRatioValue = window.devicePixelRatio || 1;
    const width = Math.max(600, heatmap.clientWidth);
    const cell = 24;
    const columns = Math.max(1, Math.floor(width / cell));
    const height = Math.max(50, Math.ceil(bank.neurons.length / columns) * cell);
    heatmap.width = width * devicePixelRatioValue;
    heatmap.height = height * devicePixelRatioValue;
    heatmap.style.height = `${height}px`;
    context2d.setTransform(devicePixelRatioValue, 0, 0, devicePixelRatioValue, 0, 0);
    context2d.clearRect(0, 0, width, height);

    const rateScale = metricName().includes('rate');
    const values = bank.neurons.map((neuron) => metricValue(bank, neuron, metricName())).filter((value) => value !== null);
    const maximum = values.length ? Math.max(...values) : 0;
    $('heatmap-min').textContent = '0';
    $('heatmap-max').textContent = rateScale ? '100%' : String(maximum);
    $('heatmap-empty').hidden = bank.neurons.length > 0;

    bank.neurons.forEach((neuron, index) => {
      const x = (index % columns) * cell;
      const y = Math.floor(index / columns) * cell;
      const value = metricValue(bank, neuron, metricName());
      const missing = value === null;
      const fraction = missing || maximum === 0 ? 0 : Math.max(0, Math.min(1, value / maximum));
      context2d.fillStyle = missing ? UNOBSERVED_GRAY : getNeuronColorStyle(fraction);
      context2d.fillRect(x + 1, y + 1, cell - 2, cell - 2);
      context2d.fillStyle = (fraction > 0.45 && fraction < 0.75) ? '#101511' : '#ffffff';
      context2d.font = '9px monospace';
      context2d.textAlign = 'center';
      context2d.textBaseline = 'middle';
      let label = '?';
      if (!missing) label = rateScale ? `${(value * 100).toFixed(0)}%` : String(neuron[metricName()]);
      context2d.fillText(label, x + cell / 2, y + cell / 2);
    });
  }

  function renderTable(bank) {
    const visible = sortedEntries(bank, sortSelect.value).filter((entry) => passesFilter(entry.neuron, bank, filterSelect.value));
    const body = $('neuron-rows');
    body.replaceChildren();
    if (visible.length === 0) {
      const row = document.createElement('tr');
      const cell = document.createElement('td');
      cell.colSpan = 8;
      cell.className = 'empty-row';
      cell.textContent = bankIsUnobserved(bank)
        ? 'Bank unobserved: it had zero opportunities in this run, so no neuron has an observation.'
        : 'No neurons match this filter.';
      row.appendChild(cell);
      body.appendChild(row);
    }
    for (const entry of visible) {
      const neuron = entry.neuron;
      const row = document.createElement('tr');
      row.tabIndex = 0;
      const cells = [
        ['th', String(neuron.neuron_index)],
        ['td', displayField(bank, neuron, 'activation_count')],
        ['td', displayField(bank, neuron, 'conditional_rate')],
        ['td', displayField(bank, neuron, 'global_rate')],
        ['td', displayField(bank, neuron, 'minimum')],
        ['td', displayField(bank, neuron, 'maximum')],
        ['td', displayField(bank, neuron, 'mean')],
        ['td', displayField(bank, neuron, 'saturation_count')],
      ];
      for (const [tag, text] of cells) {
        const cell = document.createElement(tag);
        if (tag === 'th') cell.setAttribute('scope', 'row');
        cell.textContent = text;
        row.appendChild(cell);
      }
      row.addEventListener('click', () => selectEntry(entry, row));
      row.addEventListener('keydown', (event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          selectEntry(entry, row);
        }
      });
      body.appendChild(row);
    }
    $('table-caption').textContent = `${bank.bank_identifier}: ${bank.neuron_count} neurons; sorted by ${sortSelect.value.replaceAll('_', ' ')}`;
    $('table-status').textContent = visible.length === 0
      ? 'No rows shown.'
      : `${visible.length} of ${bank.neurons.length} neurons shown. Null values mean unavailable or unobserved; select a row for details.`;
  }

  function renderBars(bank) {
    if (!renderer) return;
    disposeBars();
    entries = bank.neurons.map((neuron, index) => ({ neuron, index, bank }));
    const count = entries.length;
    if (count === 0) return;
    const columns = Math.ceil(Math.sqrt(count));
    const rows = Math.ceil(count / columns);
    const values = entries.map((entry) => metricValue(bank, entry.neuron, metricName())).filter((value) => value !== null);
    const maximum = Math.max(1, ...values);
    const geometry = new THREE.BoxGeometry(0.78, 1, 0.78);
    const material = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.48 });
    bars = new THREE.InstancedMesh(geometry, material, count);
    bars.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(count * 3), 3);
    const matrixHolder = new THREE.Object3D();
    entries.forEach((entry) => {
      const value = metricValue(bank, entry.neuron, metricName());
      const height = value === null ? 0.08 : Math.max(0.08, (value / maximum) * 9);
      matrixHolder.position.set(entry.index % columns - (columns - 1) / 2, height / 2, Math.floor(entry.index / columns) - (rows - 1) / 2);
      matrixHolder.scale.set(1, height, 1);
      matrixHolder.updateMatrix();
      bars.setMatrixAt(entry.index, matrixHolder.matrix);
      const fraction = (value === null || maximum === 0) ? 0 : Math.max(0, Math.min(1, value / maximum));
      const color = value === null ? new THREE.Color(UNOBSERVED_GRAY) : getNeuronColor(fraction);
      bars.setColorAt(entry.index, color);
    });
    scene.add(bars);
    const span = Math.max(columns, rows);
    camera.position.set(span * 1.4, span * 1.1, span * 1.6);
    navigation.target.set(0, 1, 0);
    navigation.spherical.radius = Math.max(14, span * 1.9);
    navigation.update();
  }

  function disposeBars() {
    if (bars) {
      scene.remove(bars);
      bars.geometry.dispose();
      bars.material.dispose();
      bars = null;
    }
  }

  function selectEntry(entry, rowElement) {
    const neuron = entry.neuron;
    const bank = entry.bank;
    const lines = [
      entry.bank.bank_identifier,
      `Neuron ${neuron.neuron_index}`,
      bankIsUnobserved(bank) ? 'Bank unobserved: zero bank opportunities; values are not observations.' : null,
      `Activation count: ${displayField(bank, neuron, 'activation_count')}`,
      `Bank opportunities: ${bank.bank_opportunities}`,
      `Conditional rate: ${displayField(bank, neuron, 'conditional_rate')}`,
      `Layer opportunities: ${bank.layer_opportunities}`,
      `Global rate: ${displayField(bank, neuron, 'global_rate')}`,
      `Minimum / maximum: ${displayField(bank, neuron, 'minimum')} / ${displayField(bank, neuron, 'maximum')}`,
      `Mean: ${displayField(bank, neuron, 'mean')}`,
      `Saturation: ${displayField(bank, neuron, 'saturation_count')}`,
    ];
    $('details').textContent = lines.filter((line) => line !== null).join('\n');
    container.querySelectorAll('#neuron-rows tr').forEach((row) => row.classList.remove('selected'));
    rowElement?.classList.add('selected');
  }

  function pickedEntry(event) {
    if (!renderer || !bars) return null;
    const rect = canvas.getBoundingClientRect();
    const pointer = new THREE.Vector2(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(pointer, camera);
    const hit = raycaster.intersectObject(bars)[0];
    return hit ? { hit, entry: entries[hit.instanceId] } : null;
  }

  function onHover(event) {
    const picked = pickedEntry(event);
    if (!picked) {
      tooltip.hidden = true;
      return;
    }
    const neuron = picked.entry.neuron;
    tooltip.textContent = `Neuron ${neuron.neuron_index} · activations ${displayField(picked.entry.bank, neuron, 'activation_count')} · conditional ${displayField(picked.entry.bank, neuron, 'conditional_rate')}`;
    tooltip.hidden = false;
    tooltip.style.left = `${event.offsetX + 12}px`;
    tooltip.style.top = `${event.offsetY + 12}px`;
  }

  function onClick(event) {
    const picked = pickedEntry(event);
    if (picked) selectEntry(picked.entry, null);
  }

  function updateExports() {
    const run = encodeURIComponent(runSelect.value);
    $('neurons-csv').href = `/api/runs/${run}/export/neurons.csv`;
    $('neurons-json').href = `/api/runs/${run}/export/neurons.json`;
    $('banks-csv').href = `/api/runs/${run}/export/banks.csv`;
    $('banks-json').href = `/api/runs/${run}/export/banks.json`;
  }

  // Clears every view so no earlier bank's numbers stay on screen after a failure.
  function showLoadError(error) {
    currentBank = null;
    $('bank-title').textContent = 'Bank unavailable';
    $('summary').textContent = `Unable to load bank: ${error.message}`;
    $('run-status').textContent = 'Data unavailable';
    $('neuron-rows').replaceChildren();
    $('table-caption').textContent = 'No bank loaded';
    $('table-status').textContent = 'No data is shown until the API responds again.';
    $('heatmap-empty').hidden = false;
    const heatmap = $('heatmap');
    heatmap.getContext('2d').clearRect(0, 0, heatmap.width, heatmap.height);
    disposeBars();
  }

  function showBank(bank) {
    currentBank = bank;
    $('bank-title').textContent = bank.bank_identifier;
    const unobservedNote = bankIsUnobserved(bank) ? ' Bank unobserved: zero opportunities in this run.' : '';
    $('summary').textContent = `${bank.neuron_count} neurons · bank opportunities ${bank.bank_opportunities} · layer opportunities ${bank.layer_opportunities}. Heatmap scaling: ${metricName().replaceAll('_', ' ')}.${unobservedNote}`;
    renderTable(bank);
    renderHeatmap(bank);
    renderBars(bank);
  }

  function refreshViews() {
    if (currentBank) showBank(currentBank);
  }

  async function loadBank() {
    try {
      const bank = await fetchJson(`/api/runs/${encodeURIComponent(runSelect.value)}/banks/${encodeURIComponent(bankSelect.value)}`);
      if (!mountIsActive) return;
      showBank(bank);
    } catch (error) {
      if (mountIsActive) showLoadError(error);
    }
  }

  function populateBanks() {
    const banks = runDetails.topology.filter((bank) => bank.layer_index === Number(layerSelect.value));
    bankSelect.replaceChildren(...banks.map((bank) => new Option(bank.bank_identifier, bank.bank_identifier)));
    if (banks.length) {
      loadBank();
    } else {
      showLoadError(new Error('no banks in this layer'));
    }
  }

  async function loadRun() {
    try {
      runDetails = await fetchJson(`/api/runs/${encodeURIComponent(runSelect.value)}`);
      const layers = [...new Set(runDetails.topology.map((bank) => bank.layer_index))].sort((a, b) => a - b);
      layerSelect.replaceChildren(...layers.map((layer) => new Option(`Layer ${layer}`, layer)));
      populateBanks();
      await checkPlayback(runSelect.value);
    } catch (error) {
      showLoadError(error);
    }
  }

  const MAX_CLIENT_CACHED_FRAMES = 32;
  const playbackCache = new Map();
  let playbackSamples = [];
  let currentPlaybackSample = null;
  let currentPlaybackPosition = 0;
  let playbackRequestSeq = 0;
  let playbackPlayTimer = null;

  async function checkPlayback(runId) {
    const panel = $('playback-panel');
    if (!panel) return;
    try {
      const samples = await fetchJson(`/api/runs/${encodeURIComponent(runId)}/samples`);
      if (samples && samples.length) {
        playbackSamples = samples;
        currentPlaybackSample = samples[0];
        playbackCache.clear();
        panel.hidden = false;
        const sampleSelect = $('playback-sample-select');
        if (sampleSelect) {
          sampleSelect.replaceChildren(...samples.map((s) => new Option(s.sample_id, s.sample_id)));
          sampleSelect.onchange = () => {
            currentPlaybackSample = playbackSamples.find((s) => s.sample_id === sampleSelect.value) || playbackSamples[0];
            initPlaybackScrubber();
          };
        }
        initPlaybackScrubber();
      } else {
        panel.hidden = true;
      }
    } catch {
      panel.hidden = true;
    }
  }

  function initPlaybackScrubber() {
    if (!currentPlaybackSample) return;
    const scrub = $('playback-scrub');
    const count = currentPlaybackSample.token_count || (currentPlaybackSample.token_ids ? currentPlaybackSample.token_ids.length : 1);
    if (scrub) {
      scrub.min = 0;
      scrub.max = Math.max(0, count - 1);
      scrub.value = 0;
    }
    currentPlaybackPosition = 0;
    updatePlaybackPositionLabel();
    fetchAndRenderFrame(0);
  }

  function updatePlaybackPositionLabel() {
    const label = $('playback-pos-label');
    const max = currentPlaybackSample ? Math.max(0, (currentPlaybackSample.token_count || currentPlaybackSample.token_ids?.length || 1) - 1) : 0;
    if (label) label.textContent = `${currentPlaybackPosition} / ${max}`;
  }

  async function fetchAndRenderFrame(pos) {
    if (!runSelect.value || !bankSelect.value || !currentPlaybackSample) return;
    const sampleId = currentPlaybackSample.sample_id;
    const bankId = bankSelect.value;
    const key = `${runSelect.value}:${sampleId}:${bankId}:${pos}`;

    if (playbackCache.has(key)) {
      const frame = playbackCache.get(key);
      playbackCache.delete(key);
      playbackCache.set(key, frame);
      renderPlaybackFrame(frame);
      return;
    }

    const seq = ++playbackRequestSeq;
    try {
      const payload = await fetchJson(
        `/api/runs/${encodeURIComponent(runSelect.value)}/samples/${encodeURIComponent(sampleId)}/frames?bank=${encodeURIComponent(bankId)}&start=${pos}&limit=1`
      );
      if (seq !== playbackRequestSeq) return; // stale request cancelled/discarded
      const frame = payload.frames && payload.frames[0];
      if (frame) {
        playbackCache.set(key, frame);
        while (playbackCache.size > MAX_CLIENT_CACHED_FRAMES) {
          const firstKey = playbackCache.keys().next().value;
          playbackCache.delete(firstKey);
        }
        renderPlaybackFrame(frame);
      }
    } catch (err) {
      if (seq === playbackRequestSeq) {
        const status = $('playback-status');
        if (status) status.textContent = `Error: ${err.message}`;
      }
    }
  }

  function renderPlaybackFrame(frame) {
    const status = $('playback-status');
    if (status) status.textContent = `Frame at t=${frame.position}`;
    const token = $('playback-token');
    if (token) token.textContent = frame.token_id !== undefined ? String(frame.token_id) : '-';
    const nextToken = $('playback-next-token');
    if (nextToken) nextToken.textContent = frame.predicted_next_token_id !== null && frame.predicted_next_token_id !== undefined ? String(frame.predicted_next_token_id) : '(none)';
    const expert = $('playback-expert');
    if (expert) expert.textContent = frame.expert_choice !== null && frame.expert_choice !== undefined ? String(frame.expert_choice) : 'n/a';
    const meta = $('playback-metadata');
    if (meta) {
      meta.textContent = `Logical pos: ${frame.position} · Invocation: ${frame.invocation ?? 0} · Phase: ${frame.phase ?? 'eval'} · Complete: ${frame.complete}`;
    }
  }

  const scrubEl = $('playback-scrub');
  const prevEl = $('playback-prev');
  const nextEl = $('playback-next');
  const playEl = $('playback-play');

  const onScrubInput = (e) => {
    currentPlaybackPosition = Number(e.target.value);
    updatePlaybackPositionLabel();
    fetchAndRenderFrame(currentPlaybackPosition);
  };
  const onPrevClick = () => {
    if (currentPlaybackPosition > 0) {
      currentPlaybackPosition--;
      if (scrubEl) scrubEl.value = currentPlaybackPosition;
      updatePlaybackPositionLabel();
      fetchAndRenderFrame(currentPlaybackPosition);
    }
  };
  const onNextClick = () => {
    const max = scrubEl ? Number(scrubEl.max) : 0;
    if (currentPlaybackPosition < max) {
      currentPlaybackPosition++;
      if (scrubEl) scrubEl.value = currentPlaybackPosition;
      updatePlaybackPositionLabel();
      fetchAndRenderFrame(currentPlaybackPosition);
    }
  };
  const onPlayClick = () => {
    if (playbackPlayTimer) {
      clearInterval(playbackPlayTimer);
      playbackPlayTimer = null;
      playEl.textContent = 'Play';
    } else {
      playEl.textContent = 'Pause';
      playbackPlayTimer = setInterval(() => {
        const max = scrubEl ? Number(scrubEl.max) : 0;
        if (currentPlaybackPosition < max) {
          currentPlaybackPosition++;
        } else {
          currentPlaybackPosition = 0;
        }
        if (scrubEl) scrubEl.value = currentPlaybackPosition;
        updatePlaybackPositionLabel();
        fetchAndRenderFrame(currentPlaybackPosition);
      }, 500);
    }
  };
  if (scrubEl) scrubEl.addEventListener('input', onScrubInput);
  if (prevEl) prevEl.addEventListener('click', onPrevClick);
  if (nextEl) nextEl.addEventListener('click', onNextClick);
  if (playEl) playEl.addEventListener('click', onPlayClick);

  const onDocumentKeydown = (event) => {
    const target = /** @type {any} */ (event.target);
    if (target && target.tagName && ["input", "select", "textarea"].includes(target.tagName.toLowerCase())) return;
    const panel = $('playback-panel');
    if (panel && !panel.hidden) {
      if (event.key === 'ArrowLeft' || event.key === 'a') {
        if (prevEl) prevEl.click();
      } else if (event.key === 'ArrowRight' || event.key === 'd') {
        if (nextEl) nextEl.click();
      } else if (event.key === ' ') {
        event.preventDefault();
        if (playEl) playEl.click();
      }
    }
  };
  document.addEventListener('keydown', onDocumentKeydown);

  async function loadRuns() {
    try {
      const runs = await fetchJson('/api/runs');
      if (!mountIsActive) return;
      if (!runs.length) {
        $('run-status').textContent = 'No saved runs';
        $('summary').textContent = 'No saved runs found in the server root.';
        return;
      }
      runSelect.replaceChildren(...runs.map((run) => {
        const folder = run.run_directory ? run.run_directory.split('/').filter(Boolean).pop() : '';
        const prefix = (runs.length > 1 && folder && folder !== run.run_id) ? `${folder} · ` : '';
        return new Option(`${prefix}${run.run_id} · ${run.result_label || 'unlabelled'}`, run.run_id);
      }));
      $('run-status').textContent = `${runs.length} run${runs.length === 1 ? '' : 's'} available`;
      updateExports();
      await loadRun();
    } catch (error) {
      if (!mountIsActive) return;
      $('run-status').textContent = 'API unavailable';
      $('summary').textContent = error.message;
    }
  }

  runSelect.addEventListener('change', async () => {
    updateExports();
    await loadRun();
  });
  layerSelect.addEventListener('change', populateBanks);
  bankSelect.addEventListener('change', loadBank);
  sortSelect.addEventListener('change', refreshViews);
  heatmapScale.addEventListener('change', refreshViews);
  filterSelect.addEventListener('change', refreshViews);

  initialize3d().then((ready) => {
    if (ready && currentBank) renderBars(currentBank);
  });
  loadRuns();

  return () => {
    mountIsActive = false;
    cancelAnimationFrame(animationFrameId);
    if (resizeObserver) resizeObserver.disconnect();
    if (playbackPlayTimer) clearInterval(playbackPlayTimer);
    document.removeEventListener('keydown', onDocumentKeydown);
    if (renderer) {
      renderer.dispose();
      renderer.forceContextLoss();
      renderer = null;
    }
    delete (/** @type {any} */ (window)).__observatory;
  };
}
