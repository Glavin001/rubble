// @ts-check
// The sandbox's left column: the palette (add a shape, run a generator) and the outliner
// (every object by name). The outliner draws only the rows in view, so a 20,000-object scene
// costs a few dozen elements, not 20,000.
import { GENERATORS, generate, objectAabb, sceneBounds } from './sandbox-doc.mjs';
import { h, errorMessage, SHAPE_ICON } from './sandbox-ui-dom.mjs';
import { buildVehiclePalette, VEHICLE_ICON } from './sandbox-ui-vehicles.mjs';

/** @typedef {import('./sandbox-doc.mjs').SceneDoc} SceneDoc */
/** @typedef {import('./sandbox-view.mjs').View} View */
/** @typedef {{ doc: SceneDoc, view: View, sim: import('./sandbox-world.mjs').Sim, status: (msg: string, bad?: boolean) => void }} PanelApp */

/** Default shapes the palette adds. */
const NEW_SHAPES = {
  box: { type: 'box', half: [0.5, 0.5, 0.5] },
  sphere: { type: 'sphere', radius: 0.5 },
  capsule: { type: 'capsule', radius: 0.3, halfLen: 0.4 },
};

/** Half height of a shape standing upright (capsules along Y). */
const halfHeight = (s) => (s.type === 'box' ? s.half[1] : s.type === 'sphere' ? s.radius : s.radius + s.halfLen);
/** Horizontal radius that bounds a shape in any orientation about Y. */
const reach = (s) => (s.type === 'box' ? Math.hypot(s.half[0], s.half[2]) : s.radius);

/**
 * Where a new shape goes: at the camera target's x/z, resting on the ground, or on top of
 * whatever already stands there (a bounding-sphere test, so it never starts overlapping).
 */
function restingPosition(doc, view, shape) {
  const t = view.getCamera().target;
  const ground = doc.scene.ground;
  let floor = ground.kind === 'plane' ? ground.y : t[1];
  const r = reach(shape);
  for (const o of doc.scene.objects) {
    const s = o.shape;
    const or = s.type === 'box' ? Math.hypot(...s.half) : s.type === 'sphere' ? s.radius : s.radius + s.halfLen;
    if (Math.hypot(o.position[0] - t[0], o.position[2] - t[2]) < r + or) floor = Math.max(floor, o.position[1] + or);
  }
  return [t[0], floor + halfHeight(shape) + 0.001, t[2]];
}

/**
 * Where a generated layout goes: `at`, unless its footprint would overlap objects already
 * there; then just past the scene's +x side. Bodies that start overlapping are pushed apart
 * by contact at the first step, which adds energy the scene never had.
 * @param {SceneDoc} doc @param {string} kind @param {object} params @param {number[]} at
 */
export function clearSpot(doc, kind, params, at) {
  const layout = generate(kind, params).objects;
  if (!layout.length) return at;
  const lmin = [Infinity, Infinity, Infinity], lmax = [-Infinity, -Infinity, -Infinity];
  for (const o of layout) {
    const b = objectAabb({ position: o.position ?? [0, 0, 0], rotation: o.rotation, shape: o.shape });
    for (let i = 0; i < 3; i++) { lmin[i] = Math.min(lmin[i], b.min[i]); lmax[i] = Math.max(lmax[i], b.max[i]); }
  }
  const overlaps = doc.scene.objects.some((o) => {
    const b = objectAabb(o);
    return b.max[0] > lmin[0] + at[0] && b.min[0] < lmax[0] + at[0] && b.max[2] > lmin[2] + at[2] && b.min[2] < lmax[2] + at[2]
      && b.max[1] > lmin[1] + at[1] && b.min[1] < lmax[1] + at[1];
  });
  if (!overlaps) return at;
  const scene = /** @type {{ max: number[] }} */ (sceneBounds(doc.scene));
  return [scene.max[0] - lmin[0] + 1, at[1], at[2]];
}

/** @param {HTMLElement} root @param {PanelApp} app */
export function buildPalette(root, app) {
  const { doc, view, status } = app;
  const add = (kind) => {
    const shape = NEW_SHAPES[kind];
    try {
      const { ids } = doc.apply({ op: 'add', objects: [{ shape, position: restingPosition(doc, view, shape) }] }, `Add ${kind}`);
      view.select(ids);
    } catch (e) { status(errorMessage(e), true); }
  };
  root.append(
    h('div', { class: 'section-title' }, 'Add'),
    h('div', { class: 'row' },
      ...Object.keys(NEW_SHAPES).map((k) => h('button', { class: 'add', title: `Add a ${k} at the camera target`, dataset: { add: k }, onclick: () => add(k) }, h('span', { class: 'icon' }, SHAPE_ICON[k]), ` ${k}`))),
  );
  buildVehiclePalette(root, app);

  // The generator form is built from the generator's own parameter definitions.
  const kinds = Object.keys(GENERATORS);
  const select = /** @type {HTMLSelectElement} */ (h('select', { id: 'gen-kind', onchange: () => fill() }, ...kinds.map((k) => h('option', { value: k }, GENERATORS[k].title))));
  const desc = h('div', { class: 'muted small gen-desc' });
  const fields = h('div', { class: 'gen-fields' });
  /** @type {Record<string, () => any>} */
  let readers = {};
  const fill = () => {
    const def = GENERATORS[select.value];
    desc.textContent = def.description;
    fields.replaceChildren();
    readers = {};
    for (const [name, p] of Object.entries(def.params)) {
      let input;
      if (p.type === 'boolean') {
        input = /** @type {HTMLInputElement} */ (h('input', { type: 'checkbox', checked: !!p.default }));
        readers[name] = () => input.checked;
      } else if (p.enum) {
        input = h('select', null, ...p.enum.map((v) => h('option', { value: v, selected: v === p.default }, v)));
        readers[name] = () => /** @type {HTMLSelectElement} */ (input).value;
      } else {
        input = /** @type {HTMLInputElement} */ (h('input', { type: 'number', value: String(p.default), step: p.type === 'integer' ? '1' : 'any', min: p.minimum, max: p.maximum }));
        readers[name] = () => Number(/** @type {HTMLInputElement} */ (input).value);
      }
      input.dataset.param = name;
      fields.append(h('label', { class: 'field', title: p.description }, h('span', null, name), input));
    }
  };
  const run = () => {
    const params = Object.fromEntries(Object.entries(readers).map(([k, r]) => [k, r()]));
    const t = view.getCamera().target;
    const g = doc.scene.ground;
    try {
      const at = clearSpot(doc, select.value, params, [t[0], g.kind === 'plane' ? g.y : 0, t[2]]);
      const res = doc.apply({ op: 'generate', generator: select.value, params, at }, `Generate ${GENERATORS[select.value].title.toLowerCase()}`);
      view.select(res.ids.length <= 2000 ? res.ids : []);
      status(`generated ${res.ids.length} objects${res.joints?.length ? ` and ${res.joints.length} joints` : ''}`);
    } catch (e) { status(errorMessage(e), true); }
  };
  fill();
  root.append(
    h('div', { class: 'section-title' }, 'Generate'),
    h('div', { class: 'row' }, select, h('button', { id: 'gen-run', class: 'primary', onclick: run, title: 'Add the layout at the camera target' }, 'Generate')),
    desc, fields,
  );
}

const ROW = 22;

/** @param {HTMLElement} root @param {PanelApp} app */
export function buildOutliner(root, app) {
  const { doc, view } = app;
  const count = h('span', { class: 'muted small' });
  const filter = /** @type {HTMLInputElement} */ (h('input', { type: 'search', placeholder: 'Filter by name', class: 'filter', oninput: () => { refilter(); draw(); } }));
  const spacer = h('div', { class: 'spacer' });
  const rows = h('div', { class: 'rows' });
  const scroller = h('div', { class: 'outliner-scroll', onscroll: () => draw() }, spacer, rows);
  root.append(h('div', { class: 'section-title' }, 'Scene ', count), filter, scroller);

  /** @type {any[]} */
  let list = [];
  let selected = new Set();
  const refilter = () => {
    const q = filter.value.trim().toLowerCase();
    // Vehicles first (a few at most), then the objects.
    const all = [...doc.scene.vehicles, ...doc.scene.objects];
    list = q ? all.filter((o) => o.name.toLowerCase().includes(q) || o.id === q) : all;
    count.textContent = q ? `${list.length} of ${all.length}` : `${all.length}`;
    spacer.style.height = `${list.length * ROW}px`;
  };
  // Only the rows in view (and a few either side) exist.
  const draw = () => {
    const top = scroller.scrollTop, height = scroller.clientHeight || 300;
    const first = Math.max(0, Math.floor(top / ROW) - 5);
    const last = Math.min(list.length, Math.ceil((top + height) / ROW) + 5);
    rows.style.transform = `translateY(${first * ROW}px)`;
    const out = [];
    for (let i = first; i < last; i++) {
      const o = list[i];
      const car = !o.shape;
      out.push(h('div', { class: `orow${selected.has(o.id) ? ' sel' : ''}`, dataset: { id: o.id }, title: `${o.id} · ${car ? `vehicle (${o.model})` : o.type}` },
        h('span', { class: 'icon', style: `color:${o.color}` }, car ? VEHICLE_ICON : SHAPE_ICON[o.shape.type]),
        h('span', { class: 'oname' }, o.name),
        car ? h('span', { class: 'muted small' }, 'vehicle') : o.type !== 'dynamic' ? h('span', { class: 'muted small' }, o.type) : null));
    }
    rows.replaceChildren(...out);
  };
  rows.addEventListener('click', (e) => {
    const row = /** @type {HTMLElement} */ (e.target).closest?.('.orow');
    if (!row) return;
    view.select([/** @type {HTMLElement} */ (row).dataset.id], { additive: e.shiftKey || e.ctrlKey || e.metaKey });
  });
  rows.addEventListener('dblclick', (e) => {
    const row = /** @type {HTMLElement} */ (e.target).closest?.('.orow');
    if (row) view.frame([/** @type {HTMLElement} */ (row).dataset.id]);
  });

  doc.subscribe(() => { refilter(); draw(); });
  view.onSelection((ids) => {
    selected = new Set(ids);
    // Bring a single selection made in the viewport into view.
    if (ids.length === 1) {
      const i = list.findIndex((o) => o.id === ids[0]);
      const top = i * ROW;
      if (i >= 0 && (top < scroller.scrollTop || top + ROW > scroller.scrollTop + scroller.clientHeight)) scroller.scrollTop = top - scroller.clientHeight / 2;
    }
    draw();
  });
  new ResizeObserver(() => draw()).observe(scroller);
  refilter();
  draw();
}
