// @ts-check
// The sandbox's editor chrome (sandbox.html): toolbar, HUD and physics banner over the
// viewport, status line and keyboard shortcuts, and the side panels (sandbox-ui-panels.mjs,
// sandbox-ui-inspector.mjs, sandbox-ui-agent.mjs). Every edit goes through `doc.apply`; the
// run buttons drive the Sim; nothing here keeps scene state of its own.
import { emptyScene } from './sandbox-doc.mjs';
import { h, errorMessage, typing, download } from './sandbox-ui-dom.mjs';
import { buildPalette, buildOutliner } from './sandbox-ui-panels.mjs';
import { buildInspector } from './sandbox-ui-inspector.mjs';
import { buildAgentPanel } from './sandbox-ui-agent.mjs';
import { bindDriving, buildDriveHud, deleteOps } from './sandbox-ui-vehicles.mjs';

/** @typedef {import('./sandbox-doc.mjs').SceneDoc} SceneDoc */
/** @typedef {import('./sandbox-world.mjs').Sim} Sim */
/** @typedef {import('./sandbox-view.mjs').View} View */
/** @typedef {{ name: string, title: string, description?: string }} Example */
/**
 * @typedef {object} UIApp
 * @property {SceneDoc} doc
 * @property {Sim} sim
 * @property {View} view
 * @property {any[]} tools
 * @property {{ native: boolean, registered: number, mode?: string } | null} agent
 * @property {string | null} [agentError]
 * @property {Example[]} examples
 * @property {(name: string) => Promise<void>} loadExample
 */

/** The real-time budget a step is judged against (AGENTS.md: 8 ms of GPU a step at peak). */
const STEP_BUDGET_MS = 8;

const $ = (id) => /** @type {HTMLElement} */ (document.getElementById(id));

/** @param {UIApp} app */
export function createUI(app) {
  const { doc, sim, view } = app;
  const statusEl = $('status-msg');
  let statusTimer = 0;
  /** @param {string} msg @param {boolean} [bad] */
  const status = (msg, bad = false) => {
    statusEl.textContent = msg;
    statusEl.className = bad ? 'bad' : '';
    clearTimeout(statusTimer);
    statusTimer = window.setTimeout(() => { statusEl.textContent = ''; }, bad ? 12000 : 5000);
  };
  const panelApp = { doc, view, sim, status };

  const toolbar = buildToolbar(app, status);
  buildPalette($('palette'), panelApp);
  buildOutliner($('outliner'), panelApp);
  buildInspector($('inspector'), panelApp);
  const agentPanel = buildAgentPanel($('agent'), app);
  const driveHud = buildDriveHud(app);
  const statsHud = buildHud(app);
  const hud = () => { statsHud(); driveHud(); };
  bindKeys(app, toolbar, status, bindDriving(app, status));
  view.onSelection(() => driveHud());

  const info = $('status-info');
  const updateInfo = () => {
    const s = doc.scene;
    info.textContent = `${s.objects.length} objects · ${s.joints.length} joints · ${s.vehicles.length} vehicles · rev ${doc.revision} · ${view.backend || 'no renderer'}`;
  };
  doc.subscribe(updateInfo);
  updateInfo();
  sim.subscribe(() => { hud(); toolbar.sync(); });
  doc.subscribe(() => toolbar.sync());
  toolbar.sync();
  hud();
  return { status, logCall: agentPanel.add };
}

/** The top toolbar. @param {UIApp} app @param {(m: string, bad?: boolean) => void} status */
function buildToolbar(app, status) {
  const { doc, sim, view } = app;
  const bar = $('toolbar');
  const run = async (fn) => {
    try { await fn(); } catch (e) { status(errorMessage(e), true); }
  };
  const play = h('button', { id: 'btn-play', class: 'primary', title: 'Space or P (P while driving)', onclick: () => run(() => (sim.state === 'playing' ? sim.pause() : sim.play())) }, 'Play');
  const step = h('button', { id: 'btn-step', title: 'One 1/60 s step', onclick: () => run(() => sim.step(1)) }, 'Step');
  const reset = h('button', { id: 'btn-reset', title: 'Back to the document', onclick: () => sim.reset() }, 'Reset');
  const undo = h('button', { id: 'btn-undo', onclick: () => doc.undo() }, 'Undo');
  const redo = h('button', { id: 'btn-redo', onclick: () => doc.redo() }, 'Redo');
  const fileInput = /** @type {HTMLInputElement} */ (h('input', { type: 'file', accept: '.json,application/json', hidden: true, onchange: () => openFile() }));
  const openFile = async () => {
    const f = fileInput.files?.[0];
    fileInput.value = '';
    if (!f) return;
    run(async () => {
      doc.apply({ op: 'load', scene: JSON.parse(await f.text()) }, `Open ${f.name}`);
      status(`opened ${f.name}`);
    });
  };
  const examples = /** @type {HTMLSelectElement} */ (h('select', { id: 'examples', title: 'Open an example scene', onchange: () => {
    const name = examples.value;
    examples.value = '';
    if (name) run(() => app.loadExample(name));
  } }, h('option', { value: '' }, 'Examples…'), ...app.examples.map((e) => h('option', { value: e.name, title: e.description ?? '' }, e.title))));
  const move = h('button', { id: 'btn-move', title: 'W', onclick: () => { view.setGizmo('translate'); sync(); } }, 'Move');
  const rotate = h('button', { id: 'btn-rotate', title: 'E', onclick: () => { view.setGizmo('rotate'); sync(); } }, 'Rotate');
  const name = /** @type {HTMLInputElement} */ (h('input', { id: 'scene-name', type: 'text', title: 'Scene name', onchange: () => run(() => doc.apply({ op: 'rename', name: name.value }, 'Rename scene')) }));

  bar.append(
    h('a', { class: 'brand', href: './index.html', title: 'All demos' }, 'Rubble ', h('small', null, 'sandbox')),
    h('div', { class: 'group' }, play, step, reset),
    h('div', { class: 'group' }, undo, redo),
    h('div', { class: 'group' },
      h('button', { title: 'Start an empty scene', onclick: () => run(() => doc.apply({ op: 'load', scene: { ...emptyScene(), name: 'Untitled' } }, 'New scene')) }, 'New'),
      h('button', { title: 'Open a scene .json', onclick: () => fileInput.click() }, 'Open'),
      h('button', { title: 'Download the scene as .json', onclick: () => download(`${(doc.scene.name || 'scene').replace(/[^\w.-]+/g, '_')}.json`, JSON.stringify(doc.toJSON(), null, 1)) }, 'Save'),
      examples, fileInput),
    h('div', { class: 'group' }, move, rotate, h('button', { title: 'Frame the selection or the scene (F)', onclick: () => view.frame(view.selection) }, 'Frame')),
    name,
  );

  const sync = () => {
    play.textContent = sim.state === 'playing' ? 'Pause' : 'Play';
    reset.toggleAttribute('disabled', sim.state === 'edit');
    undo.toggleAttribute('disabled', !doc.canUndo);
    redo.toggleAttribute('disabled', !doc.canRedo);
    const hist = doc.history;
    undo.title = doc.canUndo ? `Undo ${hist.undo[hist.undo.length - 1]} (Ctrl+Z)` : 'Nothing to undo';
    redo.title = doc.canRedo ? `Redo ${hist.redo[hist.redo.length - 1]} (Shift+Ctrl+Z)` : 'Nothing to redo';
    move.classList.toggle('on', view.gizmoMode === 'translate');
    rotate.classList.toggle('on', view.gizmoMode === 'rotate');
    if (document.activeElement !== name) name.value = doc.scene.name;
  };
  // Without physics Play and Step cannot run: say why on the buttons.
  sim.availability().then((a) => {
    if (a.ok) return;
    for (const b of [play, step]) { b.setAttribute('disabled', ''); b.title = `Physics unavailable: ${a.reason}`; }
  });
  return { sync, togglePlay: () => play.click(), step: () => step.click() };
}

/** The HUD over the viewport and the physics-unavailable banner. @param {UIApp} app */
function buildHud(app) {
  const { sim } = app;
  const hud = $('hud');
  const banner = $('banner');
  sim.availability().then((a) => {
    if (a.ok) return;
    banner.hidden = false;
    banner.replaceChildren(h('strong', null, 'Physics unavailable: '), a.reason, h('span', { class: 'muted' }, '. Editing, saving and the agent tools still work; Play and Step need WebGPU.'));
    console.info(`sandbox: physics unavailable (${a.reason}); the editor works without it`);
  });
  return () => {
    const s = sim.stats();
    const ms = s.lastStepMs;
    const msText = ms === null ? (s.state === 'edit' ? '—' : 'n/a') : `${ms.toFixed(2)} ms`;
    const over = ms !== null && ms > STEP_BUDGET_MS;
    hud.replaceChildren(...[
      h('span', { class: `state ${s.state}` }, s.state),
      h('span', null, `step ${s.steps}`),
      h('span', null, `${s.simulatedSeconds.toFixed(2)} s`),
      h('span', null, `${s.bodies} bodies`),
      s.vehicles ? h('span', null, `${s.vehicles} vehicles`) : null,
      h('span', null, `${s.awake} awake`),
      h('span', { class: over ? 'bad' : '', title: `GPU time of the last step against the ${STEP_BUDGET_MS} ms real-time budget` }, `${msText} / ${STEP_BUDGET_MS} ms`),
      s.lostEvents ? h('span', { class: 'bad', title: 'a World capacity ran out this frame' }, `overflow ${s.lostEvents}`) : null,
      sim.lastError ? h('span', { class: 'bad', title: sim.lastError }, 'error') : null,
    ].filter((x) => x !== null));
  };
}

/**
 * Keyboard shortcuts (not while typing in a field). While the simulation plays with vehicles
 * in the scene, driving's keys come first (W/S/A/D, arrows, Space; P pauses).
 * @param {UIApp} app @param {{ togglePlay(): void, step(): void, sync(): void }} toolbar @param {(m: string, bad?: boolean) => void} status
 * @param {{ handles(e: KeyboardEvent): boolean }} driving
 */
function bindKeys(app, toolbar, status, driving) {
  const { doc, view } = app;
  addEventListener('keydown', (e) => {
    if (typing(e)) return;
    if (driving.handles(e)) return;
    const mod = e.ctrlKey || e.metaKey;
    const key = e.key.toLowerCase();
    const sel = view.selection;
    const act = (fn) => { e.preventDefault(); try { fn(); } catch (err) { status(errorMessage(err), true); } };
    if (mod && key === 'z') act(() => (e.shiftKey ? doc.redo() : doc.undo()));
    else if (mod && key === 'y') act(() => doc.redo());
    else if (mod && key === 'd') act(() => {
      if (!sel.length) return;
      // Vehicles are copied beside the selection (the default offset), clear of the originals.
      const cars = sel.some((id) => doc.vehicle(id));
      const r = doc.apply({ op: 'duplicate', ids: sel, ...(cars ? {} : { offset: [0.25, 0, 0.25] }) }, 'Duplicate');
      view.select([...r.ids, ...(r.vehicles ?? [])]);
    });
    else if (mod || e.altKey) return;
    else if (key === 'delete' || key === 'backspace') act(() => { if (sel.length) doc.applyAll(deleteOps(doc, sel), sel.length === 1 ? 'Delete' : `Delete ${sel.length}`); });
    else if (key === 'w') act(() => { view.setGizmo('translate'); toolbar.sync(); });
    else if (key === 'e') act(() => { view.setGizmo('rotate'); toolbar.sync(); });
    else if (key === 'f') act(() => view.frame(sel));
    else if (key === ' ') act(() => toolbar.togglePlay());
    else if (key === 'escape') act(() => view.select([]));
  });
}
