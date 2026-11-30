//! Every reference scenario's spawned fleet, word for word: a digest of each run's layout and
//! fleet (every field of every `ExplicitBeams`, floats by their exact shortest form) in all
//! eight runs and three contact settings, against the digests committed in
//! `tests/data/crash_fleet_digests.json`. Written before the scenarios moved onto scenario
//! families (`crash_reference::family`), so it proves each family preset builds what its
//! scenario built. `BLESS=1` rewrites the file (only after a change meant to change a fleet).
//! `--release` (rigging the designs).

use engine_softbody::crash_reference::{self as cr, Contact, Jitter};
use std::collections::BTreeMap;

fn fnv(text: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{h:016x}")
}

/// `<id>/<contact>/<run>` to the digest of its layout and its fleet.
fn digests() -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for s in cr::all() {
        let templates = engine_softbody_authoring::crash_templates::templates_for(&s).expect("templates");
        for c in Contact::ALL {
            for run in 0..cr::RUNS {
                let b = s.build(&templates, Jitter::run(run), c).expect("build");
                let text = format!("{:?}|{:?}", b.layout, b.fleet);
                out.insert(format!("{}/{}/{run}", s.id, c.name()), fnv(&text));
            }
        }
    }
    out
}

#[test]
fn every_scenario_spawns_the_committed_fleet() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/crash_fleet_digests.json");
    let got = digests();
    if std::env::var("BLESS").is_ok() {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, serde_json::to_string_pretty(&got).unwrap() + "\n").unwrap();
        return;
    }
    let mut want: BTreeMap<String, String> = serde_json::from_str(&std::fs::read_to_string(&path).expect("tests/data/crash_fleet_digests.json")).unwrap();
    // A platform whose arithmetic library rounds some function differently in the last bit
    // builds some fleets a bit apart (found on Linux for the SUV's scenarios, S02 and S09):
    // its own digests for those fleets, where it has them, in
    // `tests/data/crash_fleet_digests.<os>.json` (the same keys; `BLESS=1` does not write it:
    // copy the values this test prints on that platform).
    let overlay = path.with_file_name(format!("crash_fleet_digests.{}.json", std::env::consts::OS));
    if let Ok(text) = std::fs::read_to_string(&overlay) {
        let over: BTreeMap<String, String> = serde_json::from_str(&text).unwrap();
        assert!(over.keys().all(|k| want.contains_key(k)), "{}: a key no scenario has", overlay.display());
        want.extend(over);
    }
    let diff: BTreeMap<&String, &String> = want.keys().filter(|k| got.get(*k) != want.get(*k)).filter_map(|k| got.get(k).map(|v| (k, v))).collect();
    assert!(
        diff.is_empty() && got.len() == want.len(),
        "{} of {} fleets differ on {}; this platform builds them as: {}",
        diff.len(),
        want.len(),
        std::env::consts::OS,
        serde_json::to_string(&diff).unwrap()
    );
}
