// @ts-check
// Small helpers the sandbox's UI modules share: element building, number formatting and the
// Euler <-> quaternion conversion the inspector shows rotations in (degrees, XYZ order, as
// three's Euler default, so the gizmo and the fields agree).

/**
 * An element: `h('button', { class: 'x', onclick }, 'text', child)`. Attributes starting with
 * `on` are listeners; `dataset`, `style` (string) and boolean attributes are handled.
 * @param {string} tag
 * @param {Record<string, any> | null} [attrs]
 * @param {...(Node | string | number | null | undefined | false)} children
 * @returns {HTMLElement}
 */
export function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs ?? {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'class') el.className = v;
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else if (k in el && typeof v !== 'string') /** @type {any} */ (el)[k] = v;
    else el.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of children) if (c !== null && c !== undefined && c !== false) el.append(c instanceof Node ? c : String(c));
  return el;
}

/** A number for a field: up to 4 decimals, no trailing zeros. @param {number} v */
export const fmt = (v) => (Number.isFinite(v) ? String(Math.round(v * 1e4) / 1e4) : String(v));

/** A mass or other quantity for reading: 3 significant digits. @param {number} v */
export const fmt3 = (v) => (Math.abs(v) >= 1000 ? Math.round(v).toLocaleString('en') : String(Number(v.toPrecision(3))));

/** Quaternion [x, y, z, w] -> Euler XYZ degrees. @param {number[]} q @returns {[number, number, number]} */
export function quatToEulerDeg(q) {
  const [x, y, z, w] = q;
  // The rotation matrix's entries three's Euler.setFromRotationMatrix reads for 'XYZ'.
  const m11 = 1 - 2 * (y * y + z * z), m12 = 2 * (x * y - z * w), m13 = 2 * (x * z + y * w);
  const m22 = 1 - 2 * (x * x + z * z), m23 = 2 * (y * z - x * w);
  const m32 = 2 * (y * z + x * w), m33 = 1 - 2 * (x * x + y * y);
  const ey = Math.asin(Math.max(-1, Math.min(1, m13)));
  let ex, ez;
  if (Math.abs(m13) < 0.9999999) {
    ex = Math.atan2(-m23, m33);
    ez = Math.atan2(-m12, m11);
  } else {
    ex = Math.atan2(m32, m22);
    ez = 0;
  }
  const d = 180 / Math.PI;
  return [ex * d, ey * d, ez * d];
}

/** Euler XYZ degrees -> quaternion [x, y, z, w]. @param {number[]} e @returns {[number, number, number, number]} */
export function eulerDegToQuat(e) {
  const r = Math.PI / 360;
  const c1 = Math.cos(e[0] * r), c2 = Math.cos(e[1] * r), c3 = Math.cos(e[2] * r);
  const s1 = Math.sin(e[0] * r), s2 = Math.sin(e[1] * r), s3 = Math.sin(e[2] * r);
  return [
    s1 * c2 * c3 + c1 * s2 * s3,
    c1 * s2 * c3 - s1 * c2 * s3,
    c1 * c2 * s3 + s1 * s2 * c3,
    c1 * c2 * c3 - s1 * s2 * s3,
  ];
}

/** A message from an error or a refused op (SandboxError fields when present). */
export function errorMessage(e) {
  if (!e) return 'unknown error';
  const path = e.path ? ` (${e.path})` : '';
  return `${e.message ?? String(e)}${path}`;
}

/** Whether a key event comes from a text field (shortcuts leave those alone). @param {KeyboardEvent} e */
export function typing(e) {
  const t = /** @type {HTMLElement | null} */ (e.target);
  if (!t) return false;
  const tag = t.tagName;
  if (tag === 'TEXTAREA' || tag === 'SELECT' || t.isContentEditable) return true;
  if (tag !== 'INPUT') return false;
  const type = /** @type {HTMLInputElement} */ (t).type;
  return !['checkbox', 'radio', 'button', 'color', 'range'].includes(type);
}

/** Saves `text` as a file download. @param {string} name @param {string} text */
export function download(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  const a = h('a', { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** The icon character for a shape kind in lists. */
export const SHAPE_ICON = { box: '■', sphere: '●', capsule: '⬮' };
