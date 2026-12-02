// @ts-check
// The sandbox's agent panel: which WebMCP the page registered its tools with (the browser's
// own or the polyfill), the tools (click: description and input schema), a live log of every
// tool call from any path (click: input and result), and a "Try" box that runs a tool through
// `window.sandbox.call`, exactly as an agent would.
import { h } from './sandbox-ui-dom.mjs';

/** @typedef {{ name: string, title: string, description: string, inputSchema: object, annotations?: { readOnlyHint?: boolean } }} ToolInfo */
/** @typedef {{ name: string, input: any, result: any, ms: number, at: number }} CallEntry */

const MAX_LOG = 200;

/**
 * @param {HTMLElement} root
 * @param {{ tools: ToolInfo[], agent: { native: boolean, registered: number, mode?: string } | null, agentError?: string | null }} app
 */
export function buildAgentPanel(root, app) {
  // 'none': no document.modelContext (not a secure context, or the polyfill did not load);
  // window.sandbox.call still works.
  const mode = app.agent ? (app.agent.mode ?? (app.agent.native ? 'native' : 'polyfill')) : 'none';
  const badge = h('span', {
    class: `badge ${mode === 'native' ? 'ok' : mode === 'polyfill' ? 'warn' : 'bad'}`, id: 'webmcp-badge',
    title: mode === 'none' ? (app.agentError ?? 'no document.modelContext here; window.sandbox.call still works') : `${app.agent?.registered ?? 0} tools registered with document.modelContext`,
  }, mode === 'none' ? 'WebMCP: unavailable' : `WebMCP: ${mode}`);
  const detailText = h('pre', { class: 'detail' });
  const detail = h('div', { class: 'detail-box', hidden: true },
    h('button', { class: 'close', title: 'Close', onclick: () => { detail.hidden = true; } }, '\u00D7'), detailText);
  const show = (title, obj) => {
    detail.hidden = false;
    detailText.textContent = `${title}\n${typeof obj === 'string' ? obj : JSON.stringify(obj, null, 2)}`;
  };

  const toolList = h('div', { class: 'tool-list' }, ...app.tools.map((t) => h('div', {
    class: 'tool', dataset: { name: t.name }, title: t.description,
    onclick: () => {
      tryName.value = t.name;
      show(`${t.name} - ${t.title}${t.annotations?.readOnlyHint ? ' (read only)' : ''}\n\n${t.description}\n\ninput schema:`, t.inputSchema);
    },
  }, h('code', null, t.name), h('span', { class: 'muted' }, ` ${t.title}`))));

  const log = h('div', { class: 'call-log', id: 'call-log' });
  /** @param {CallEntry} c */
  const add = (c) => {
    const ok = c.result?.ok !== false;
    const time = new Date(c.at).toTimeString().slice(0, 8);
    const row = h('div', { class: `call ${ok ? '' : 'failed'}`, onclick: () => show(`${c.name} at ${time}, ${c.ms.toFixed(1)} ms\n\ninput:\n${JSON.stringify(c.input, null, 2)}\n\nresult:`, abbreviate(c.result)) },
      h('span', { class: 'muted' }, time), ' ', h('code', null, c.name), ' ',
      h('span', { class: ok ? 'ok' : 'bad' }, ok ? 'ok' : (c.result?.error?.code ?? 'error')), ' ',
      h('span', { class: 'muted' }, `${c.ms.toFixed(1)} ms`));
    log.prepend(row);
    while (log.childElementCount > MAX_LOG) log.lastElementChild?.remove();
  };

  const tryName = /** @type {HTMLInputElement} */ (h('input', { type: 'text', placeholder: 'tool name', list: 'tool-names', id: 'try-name' }));
  const tryInput = /** @type {HTMLTextAreaElement} */ (h('textarea', { id: 'try-input', rows: 3, spellcheck: false, placeholder: '{ }' }, '{}'));
  const run = async () => {
    let input;
    try {
      input = tryInput.value.trim() ? JSON.parse(tryInput.value) : {};
    } catch (e) {
      show('input is not JSON:', String(e.message ?? e));
      return;
    }
    const sandbox = /** @type {any} */ (window).sandbox;
    if (!sandbox?.call) { show('window.sandbox is not installed', ''); return; }
    const result = await sandbox.call(tryName.value.trim(), input);
    show(`${tryName.value} result:`, abbreviate(result));
  };
  tryInput.addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); } });

  root.append(
    h('div', { class: 'section-title' }, 'Agent ', badge, h('span', { class: 'muted small' }, ` ${app.tools.length} tools`)),
    h('details', { class: 'tools' }, h('summary', null, 'Tools'), toolList),
    h('div', { class: 'small muted' }, 'Calls'),
    log,
    h('div', { class: 'try' },
      h('div', { class: 'row' }, tryName, h('button', { class: 'primary', onclick: run, id: 'try-run', title: 'Ctrl+Enter' }, 'Try')),
      tryInput,
      h('datalist', { id: 'tool-names' }, ...app.tools.map((t) => h('option', { value: t.name })))),
    detail,
  );
  return { add };
}

/** A result for display: a screenshot's data URL shortened. */
function abbreviate(result) {
  if (result && typeof result.dataUrl === 'string' && result.dataUrl.length > 120) {
    return { ...result, dataUrl: `${result.dataUrl.slice(0, 60)}... (${result.dataUrl.length} characters)` };
  }
  return result;
}
