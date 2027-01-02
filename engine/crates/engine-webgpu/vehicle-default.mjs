// Same export as the scenario matrix. Missing assets must stop a run before
// a different vehicle can be simulated under a kit-labelled result.
export const KIT = Object.freeze({
  id: 'kit_midsize', design: 'kit_midsize', name: 'Vehicle Kit midsize sedan',
  base: './__mods/kit_midsize_new', mod: '/__mods/kit_midsize_new',
  pc: 'kit_midsize/kit_midsize.pc', missing: 'run engine/scripts/build-web.sh with the Vehicle Kit midsize design',
});

// The kit's rally hatch, beside the sedan. Its livery is in its model, so its paint is
// not the page's to choose: `livery` is the livery's main colour, what a paint chip is.
export const RALLY = Object.freeze({
  id: 'kit_rally', design: 'kit_rally', name: 'Vehicle Kit rally hatch',
  base: './__mods/kit_rally_new', mod: '/__mods/kit_rally_new', livery: [0.74, 0.71, 0.62],
  pc: 'kit_rally/kit_rally.pc', missing: 'run engine/scripts/build-web.sh with the Vehicle Kit rally design',
});

// The kit's family sedan, written the same way: its paint is in its model too.
export const SEDAN = Object.freeze({
  id: 'kit_sedan', design: 'kit_sedan', name: 'Vehicle Kit family sedan',
  base: './__mods/kit_sedan_new', mod: '/__mods/kit_sedan_new', livery: [0.40, 0.014, 0.018],
  pc: 'kit_sedan/kit_sedan.pc', missing: 'run engine/scripts/build-web.sh with the Vehicle Kit family sedan design',
});

// The kit's cars, the default first: every page with a car menu offers them all.
export const KITS = Object.freeze([KIT, RALLY, SEDAN]);
export const kitMods = () => Object.fromEntries(KITS.map((k) => [k.id, k]));
export const isKit = (id) => KITS.some((k) => k.id === id);

export function selectCar(qs, mods, available) {
  const key = qs.get('car') ?? KIT.id;
  if (key === 'sedan') return key; // explicit authored regression
  if (!Object.hasOwn(mods, key)) throw new Error(`Unknown vehicle: ${key}`);
  if (available && !available[key]) throw new Error(`${mods[key].name} unavailable. ${mods[key].missing}`);
  return key;
}

// Labs that import JBeam folders directly use mod + pc instead of car.
export function applyKit(qs) {
  if (qs.has('truck') || (qs.has('mod') && qs.get('mod') !== KIT.mod)) return;
  if (!qs.has('mod') && qs.has('car') && qs.get('car') !== KIT.id) return;
  qs.delete('car');
  qs.set('mod', KIT.mod);
  if (!qs.has('pc')) qs.set('pc', KIT.pc);
  if (!qs.has('wheels')) qs.set('wheels', 'raycast');
}

export function checkKitFiles(base, list, pc) {
  if (!base.endsWith(KIT.mod)) return;
  if (list.filter(path => path.endsWith('.pc')).length !== 1)
    throw new Error('Missing or ambiguous Vehicle Kit midsize configuration');
  for (const file of [KIT.pc, pc, 'kit_midsize/kit_midsize_body.jbeam', 'kit_midsize/kit_midsize.jbeam', 'kit_midsize/kit_midsize.rskin', 'kit_midsize/kit_midsize.glb']) {
    if (!list.includes(file)) throw new Error(`Missing ${base}/${file}. ${KIT.missing}`);
  }
}

// Validate the bytes selected by the loader too. A stale manifest can
// contain both models, with a different car listed ahead of the kit.
export function verifyKitSelection(base, pcName, pcText, names, list) {
  if (!base.endsWith(KIT.mod)) return;
  const c = JSON.parse(pcText);
  for (const part of Object.values(c.parts ?? {})) {
    if (!list.includes(`kit_midsize/${part}.jbeam`)) throw new Error(`Missing configured part ${part}`);
  }
  const prefix = 'kit_midsize/kit_midsize' + (names.detail === 'lite' ? '.lite' : '');
  if (pcName !== KIT.pc || c.model !== KIT.id || c.mainPartName !== KIT.id ||
      c.parts?.kit_midsize_body !== 'kit_midsize_body' ||
      names.glbName !== prefix + '.glb' || names.skinName !== prefix + '.rskin')
    throw new Error('Mismatched Vehicle Kit midsize configuration or body mesh');
}

/**
 * A vehicle folder's render model files for a detail: `'full'` its art (`<x>.glb`,
 * `<x>.rskin`), `'lite'` the lighter render beside it (`<x>.lite.glb`, `.lite.rskin`:
 * the vehicle generator's same design meshed coarser and bound to the same lattice; the
 * physics files are the same), or the art when the folder has no lighter one.
 * `{ glbName, skinName, detail (the one found), hasLite }`.
 */
export function modModelNames(list, detail = 'full') {
  const lite = (f) => /\.lite\.(glb|rskin)$/.test(f);
  const pick = (want) => {
    const skinName = list.find((f) => f.endsWith('.rskin') && lite(f) === want);
    const glbName = skinName && list.find((f) => f.endsWith('.glb') && f.includes('/') && lite(f) === want);
    return { glbName, skinName };
  };
  const hasLite = !!pick(true).skinName;
  const useLite = detail === 'lite' && hasLite;
  return { ...pick(useLite), detail: useLite ? 'lite' : 'full', hasLite };
}
