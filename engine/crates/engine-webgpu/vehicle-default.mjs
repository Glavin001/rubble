// Same export as the scenario matrix. Missing assets must stop a run before
// a different vehicle can be simulated under a kit-labelled result.
export const KIT = Object.freeze({
  id: 'kit_midsize', design: 'kit_midsize', name: 'Vehicle Kit midsize sedan',
  base: './__mods/kit_midsize_new', mod: '/__mods/kit_midsize_new',
  pc: 'kit_midsize/kit_midsize.pc', missing: 'run engine/scripts/build-web.sh with the Vehicle Kit midsize design',
});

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
  for (const file of [KIT.pc, pc, 'kit_midsize/kit_midsize.jbeam', 'kit_midsize/kit_midsize.rskin', 'kit_midsize/kit_midsize.glb']) {
    if (!list.includes(file)) throw new Error(`Missing ${base}/${file}. ${KIT.missing}`);
  }
}
