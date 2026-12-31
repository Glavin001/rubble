// Where a page that stops answering is: attaches while it still answers, waits, then pauses
// it a few times and prints its stack (the wasm functions' names too).
//
//     CHROME_ARGS="--remote-debugging-port=9333" ... chrome.py ...
//     node where.mjs [--port 9333] [--after SECONDS] [--times 3]
//
// Needs Node 22 (its own WebSocket).
const arg = (name, or) => { const i = process.argv.indexOf(name); return i < 0 ? or : process.argv[i + 1]; };
const port = arg("--port", "9333"), times = +arg("--times", "3"), after = +arg("--after", "60");
let pages = [];
for (let t = 0; t < 120 && !pages.length; t++) {
  pages = await fetch(`http://127.0.0.1:${port}/json`).then((r) => r.json(), () => []);
  pages = pages.filter((p) => p.type === "page" && !p.url.startsWith("about:"));
  if (!pages.length) await new Promise((r) => setTimeout(r, 1000));
}
for (const page of pages) {
  console.log(`${page.url.slice(0, 120)}`);
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((ok, no) => { ws.onopen = ok; ws.onerror = no; });
  const waiting = new Map(), paused = [];
  let n = 0;
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.id) waiting.get(d.id)?.(d);
    if (d.method === "Debugger.paused") paused.shift()?.(d.params.callFrames);
  };
  const within = (p, s) => Promise.race([p, new Promise((r) => setTimeout(r, s * 1000, null))]);
  const send = (method, params = {}) => within(new Promise((r) => { waiting.set(++n, r); ws.send(JSON.stringify({ id: n, method, params })); }), 60);
  if (!(await send("Debugger.enable"))) { console.log("  it answers no longer: attach earlier"); ws.close(); continue; }
  await new Promise((r) => setTimeout(r, after * 1000));
  for (let k = 0; k < times; k++) {
    const at = new Promise((r) => paused.push(r));
    send("Debugger.pause");
    const frames = await within(at, 20);
    if (!frames) { console.log(`  pause ${k + 1}: none in 20 s (the page idles, or is inside a call of the browser's)`); paused.length = 0; continue; }
    console.log(`  pause ${k + 1}:`);
    for (const f of frames.slice(0, 40)) console.log(`    ${f.functionName || "(anonymous)"}`);
    await send("Debugger.resume");
    await new Promise((r) => setTimeout(r, 1000));
  }
  ws.close();
}
process.exit(0);
