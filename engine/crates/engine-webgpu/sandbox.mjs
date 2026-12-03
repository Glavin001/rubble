// @ts-check
// The sandbox page (sandbox.html): any rigid scene built at runtime, by people in the editor
// and by agents through WebMCP tools. The scene document (sandbox-doc.mjs) is the source of
// truth: the UI and the tools change it only by `doc.apply(op)`, the viewport draws it, and
// the World is built from it on Play and thrown away on Reset.
//
//   ?scene=<name>  open an example from sandbox-scenes/ (index.json lists them)
//   ?new           start with an empty scene
//   otherwise      the autosaved scene, or the first example on a first visit
//
// For automated checks: window.__sandboxReady = true once everything is wired, or
// window.__sandboxError = message when start-up failed.
import { SceneDoc, validateScene, emptyScene } from './sandbox-doc.mjs';
import { Sim } from './sandbox-world.mjs';
import { View } from './sandbox-view.mjs';
import { createUI } from './sandbox-ui.mjs';
import { errorMessage } from './sandbox-ui-dom.mjs';

const STORAGE_KEY = 'rubble.sandbox.scene.v1';
const EXAMPLES = './sandbox-scenes/';

/** @returns {Promise<import('./sandbox-ui.mjs').Example[]>} */
async function loadExampleList() {
  try {
    const r = await fetch(`${EXAMPLES}index.json`);
    if (!r.ok) return [];
    return (await r.json()).examples ?? [];
  } catch {
    return [];
  }
}

/** An example scene, validated. @param {string} name */
async function fetchExample(name) {
  if (!/^[\w-]+$/.test(name)) throw new Error(`no example named ${name}`);
  const r = await fetch(`${EXAMPLES}${name}.json`);
  if (!r.ok) throw new Error(`no example named ${name} (${r.status})`);
  return validateScene(await r.json());
}

/** The saved scene, or null (storage can be absent, blocked or hold an older format). */
function savedScene() {
  try {
    const text = localStorage.getItem(STORAGE_KEY);
    return text ? validateScene(JSON.parse(text)) : null;
  } catch (e) {
    console.info('sandbox: the saved scene was not loaded:', errorMessage(e));
    return null;
  }
}

/** The scene the page opens with, and a note for the status line when the request failed. */
async function initialScene(examples) {
  const qs = new URLSearchParams(location.search);
  if (qs.has('new')) return { scene: emptyScene(), note: '' };
  const asked = qs.get('scene');
  if (asked) {
    try {
      return { scene: await fetchExample(asked), note: '' };
    } catch (e) {
      return { scene: savedScene() ?? emptyScene(), note: errorMessage(e) };
    }
  }
  const saved = savedScene();
  if (saved) return { scene: saved, note: '' };
  // A first visit opens a small example, so the viewport is not empty.
  if (examples.length) {
    try { return { scene: await fetchExample(examples[0].name), note: '' }; } catch { /* fall through */ }
  }
  return { scene: emptyScene(), note: '' };
}

/** Writes the document to localStorage a moment after the last change (try/catch: optional). */
function autosave(doc) {
  let timer = 0;
  doc.subscribe(() => {
    clearTimeout(timer);
    timer = window.setTimeout(() => {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(doc.toJSON()));
      } catch (e) {
        console.info('sandbox: autosave skipped:', errorMessage(e));
      }
    }, 400);
  });
}

/** Tools and WebMCP: imported here so the editor still starts if either fails to load. */
async function installTools(app, onCall) {
  let tools = [], agent = null, agentError = null;
  try {
    const { createTools } = await import('./sandbox-tools.mjs');
    tools = createTools(app);
  } catch (e) {
    agentError = `the tools did not load: ${errorMessage(e)}`;
    console.error('sandbox:', e);
    return { tools, agent, agentError };
  }
  try {
    const { installAgent } = await import('./sandbox-agent.mjs');
    agent = await installAgent(tools, { onCall });
  } catch (e) {
    agentError = `WebMCP registration failed: ${errorMessage(e)}`;
    console.error('sandbox:', e);
  }
  return { tools, agent, agentError };
}

async function main() {
  const examples = await loadExampleList();
  const { scene, note } = await initialScene(examples);
  const doc = new SceneDoc(scene);
  const sim = new Sim(doc);
  const view = new View(/** @type {HTMLElement} */ (document.getElementById('viewport')), doc, sim);
  await view.init();

  // Calls made before the agent panel exists are kept and shown once it does.
  /** @type {any[]} */
  const early = [];
  let logCall = (c) => { early.push(c); };
  const { tools, agent, agentError } = await installTools({ doc, sim, view }, (c) => logCall(c));

  const loadExample = async (name) => {
    const ex = examples.find((e) => e.name === name);
    doc.apply({ op: 'load', scene: await fetchExample(name) }, `Open ${ex?.title ?? name}`);
    view.select([]);
  };
  const ui = createUI({ doc, sim, view, tools, agent, agentError, examples, loadExample });
  logCall = ui.logCall;
  for (const c of early) ui.logCall(c);
  if (note) ui.status(note, true);
  else if (agentError) ui.status(agentError, true);
  autosave(doc);
  // For scripts and the console (the agent tools are on window.sandbox).
  Object.assign(window, { __sandbox: { doc, sim, view } });
  /** @type {any} */ (window).__sandboxReady = true;
}

main().catch((e) => {
  console.error('sandbox:', e);
  /** @type {any} */ (window).__sandboxError = errorMessage(e);
  const el = document.getElementById('banner');
  if (el) { el.hidden = false; el.className = 'banner fatal'; el.textContent = `The sandbox failed to start: ${errorMessage(e)}`; }
});
