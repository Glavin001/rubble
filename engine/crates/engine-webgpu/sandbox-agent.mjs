// @ts-check
// Registers the sandbox's tools with WebMCP and exposes them on `window.sandbox`, so a browser
// agent, a script and the page's own UI all run the same tools the same way.
//
// WebMCP draft followed: the Web Machine Learning Community Group draft
// (https://webmachinelearning.github.io/webmcp/) as implemented by @w3c/webmcp-polyfill 0.2.1,
// whose types come from webmcp-types 0.2.1 (checked against the package's README, index.d.ts
// and dist/index.js):
//   document.modelContext.registerTool({ name, title?, description, inputSchema?, outputSchema?,
//     annotations?: { readOnlyHint, untrustedContentHint, consequentialHint, debugging },
//     execute(input, { signal }) }, { signal?, exposedTo? }) -> Promise<void>
//     - unregistered by aborting `signal`; a second tool with the same name is refused
//       (InvalidStateError); names are 1-128 of [A-Za-z0-9_.-]; the description must not be empty.
//   document.modelContext.getTools() -> Promise<Tool[]>
//   document.modelContext.executeTool(tool, input) -> Promise<string>: the callback's return
//     value, JSON-serialised. A plain JSON object is the result: no MCP content array.
//     A callback that throws reaches the caller only as a generic OperationError, so our tools
//     return their errors as values ({ ok: false, error }) and never throw.
//   The polyfill: `installWebMCP()` from the package's index.js installs document.modelContext
//   in a secure context when the browser has none (it never replaces a native one, even a
//   partial one); it validates nothing about input (callbacks must, and ours do).
// The polyfill is vendored into generated/webmcp by vendor-webmcp.mjs (no CDN at run time) and
// loaded only where the browser has no native document.modelContext.

/** @typedef {import('./sandbox-tools.mjs').SandboxTool} SandboxTool */
/**
 * @typedef {{ name: string, input: unknown, result: object, ms: number, at: number,
 *   via: 'webmcp' | 'script' | 'page' }} SandboxCall
 */

const ORIGINAL = Symbol('sandbox.originalExecute');
const POLYFILL = './generated/webmcp/index.js';

/**
 * Registers `tools` with WebMCP and exposes them on `window.sandbox`.
 * Every tool's `execute` is wrapped in place so `onCall` hears about calls from any path:
 * WebMCP, `window.sandbox.call` and the UI calling `tool.execute` itself.
 * @param {SandboxTool[]} tools
 * @param {{ onCall?: (call: SandboxCall) => void }} [options]
 * @returns {Promise<{ native: boolean, registered: number, mode: 'native' | 'polyfill' | 'none', unregister(): void }>}
 */
export async function installAgent(tools, { onCall } = {}) {
  /** @param {SandboxTool} tool @param {unknown} input @param {SandboxCall['via']} via */
  const run = async (tool, input, via) => {
    const t0 = performance.now();
    const result = await /** @type {any} */ (tool)[ORIGINAL](input);
    const ms = performance.now() - t0;
    if (onCall) {
      // The log is for people watching; a failing listener must not change the tool's answer.
      try { onCall({ name: tool.name, input, result, ms, at: Date.now(), via }); } catch (e) { console.error('sandbox onCall:', e); }
    }
    return result;
  };
  for (const tool of tools) {
    // Re-installing wraps the original again rather than the previous wrapper.
    const t = /** @type {any} */ (tool);
    t[ORIGINAL] ??= tool.execute.bind(tool);
    tool.execute = (input) => run(tool, input, 'page');
  }
  const byName = new Map(tools.map((t) => [t.name, t]));

  /** Runs a tool by name, the same path an agent's call takes. */
  const call = async (name, input = {}) => {
    const tool = byName.get(name);
    if (!tool) return { ok: false, error: { code: 'notFound', message: `no tool '${name}'; window.sandbox.tools lists them` } };
    return run(tool, input, 'script');
  };

  const g = /** @type {any} */ (globalThis);
  const webmcp = { native: false, registered: 0, mode: /** @type {'native' | 'polyfill' | 'none'} */ ('none') };
  g.sandbox = Object.assign(g.sandbox ?? {}, { tools, call, webmcp });

  const controller = new AbortController();
  const doc = g.document;
  if (doc) {
    webmcp.native = 'modelContext' in doc && !!doc.modelContext;
    if (!webmcp.native && g.isSecureContext) {
      try {
        const polyfill = await import(POLYFILL);
        polyfill.installWebMCP();
      } catch (e) {
        console.warn('WebMCP polyfill not installed:', e);
      }
    }
    const mc = doc.modelContext;
    if (mc && typeof mc.registerTool === 'function') {
      webmcp.mode = webmcp.native ? 'native' : 'polyfill';
      const settled = await Promise.allSettled(tools.map((tool) => Promise.resolve().then(() => mc.registerTool({
        name: tool.name,
        title: tool.title,
        description: tool.description,
        inputSchema: tool.inputSchema,
        annotations: tool.annotations,
        // The draft passes (input, { signal }); our tools finish quickly or are bounded
        // (a step of at most 600), so the cancellation signal is not used.
        execute: (input) => run(tool, input ?? {}, 'webmcp'),
      }, { signal: controller.signal }))));
      settled.forEach((s, i) => {
        if (s.status === 'fulfilled') webmcp.registered++;
        else console.warn(`WebMCP: ${tools[i].name} not registered:`, s.reason);
      });
    }
  }

  return {
    native: webmcp.native,
    registered: webmcp.registered,
    mode: webmcp.mode,
    unregister() {
      controller.abort();
      webmcp.registered = 0;
    },
  };
}
