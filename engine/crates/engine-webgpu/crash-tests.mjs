// The crashes of crash-tests.json as links into the Vehicle Lab. tools/crash-replay/tests.py runs the
// same list in the crash solver and makes the page of recordings, which the site has at crash-tests/.
export const speed = (t) => `${t.kmh} km/h${t.each ? ' each' : ''}`;
export const liveHref = (t) => `./vehicle-lab.html?car=kit_rally&visual=full&play=1&surface=1&${t.live}`;
export const recordingHref = (t) => `./crash-tests/index.html#${t.id}`;
