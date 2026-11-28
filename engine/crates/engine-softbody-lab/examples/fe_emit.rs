//! A coarse car (FE import's intermediate format, `authoring::fe_import::coarse`) as a
//! vehicle folder: validated, its springs and dampers fitted to the 2 kHz step, written as
//! the generated cars are (`<name>/<name>.jbeam`, part files, `<name>.pc`, `crash.json`,
//! `files.json`), reloaded and linted. A hard lint failure is a non-zero exit, and nothing is
//! written unless `--allow-lint-failures` (for debugging).
//!
//! ```bash
//! cargo run --release -p engine-softbody-lab --example fe_emit -- COARSE.json --out DIR [--visual VISUAL_DIR] [--allow-lint-failures]
//! ```
//! `--visual VISUAL_DIR`: `fe_visual.py`'s output (`visual.json` and its `.glb`) bound to the
//! car's nodes (`fe_import::bind`) and written with it (`<name>.glb`, `<name>.rskin`, the
//! flexbody rows): the follow-up to an `fe_convert` run, `fe_emit DIR/coarse.json --out DIR
//! --visual VISUAL_DIR`.
//! The folder then runs in the crash suite as `RUBBLE_LOCAL_MODS=<parent of DIR> crash_ref S11
//! --set car=local:<DIR's name>/<name>/<name>.pc`. Guide: `engine/docs/fe-import.md`.

use engine_softbody_authoring::authoring::{fe_import, lint};
use std::path::PathBuf;

fn main() {
    if let Err(e) = run() {
        eprintln!("fe_emit: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| {
        a.iter()
            .position(|x| x == k)
            .and_then(|i| a.get(i + 1))
            .cloned()
    };
    let input = a
        .first()
        .filter(|x| !x.starts_with("--"))
        .ok_or("usage: fe_emit COARSE.json --out DIR [--visual VISUAL_DIR] [--allow-lint-failures]")?;
    let out = PathBuf::from(opt("--out").ok_or("--out DIR")?);
    let allow = a.iter().any(|x| x == "--allow-lint-failures");
    let text = std::fs::read_to_string(input).map_err(|e| format!("{input}: {e}"))?;
    let visual = opt("--visual").map(|d| fe_import::bind::load_visual(std::path::Path::new(&d))).transpose()?;
    let c = fe_import::convert_with(&text, visual.as_ref().map(|(g, i)| (g, &i[..])))?;
    print!("{}", c.fit.text());
    if let Some(b) = &c.bind {
        print!("{}", b.text());
        let path = out.join("bind_report.json");
        std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
        std::fs::write(&path, serde_json::to_string_pretty(b).unwrap()).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    lint::print(
        &format!("{}: lint (no render mesh)", c.car.name),
        &c.gate.findings,
    );
    print!("{}", c.gate.summary(&c.car));
    if c.gate.hard > 0 && !allow {
        return Err(format!(
            "{} hard lint failures: nothing written (--allow-lint-failures writes it anyway)",
            c.gate.hard
        ));
    }
    let mut bytes = 0;
    for (p, data) in &c.files {
        let path = out.join(p);
        std::fs::create_dir_all(path.parent().unwrap())
            .map_err(|e| format!("{}: {e}", path.display()))?;
        std::fs::write(&path, data).map_err(|e| format!("{}: {e}", path.display()))?;
        bytes += data.len();
    }
    // (the folder on disk is the bytes the gate loaded)
    for (p, data) in &c.files {
        if std::fs::read(out.join(p)).map_err(|e| format!("{p}: {e}"))? != *data {
            return Err(format!(
                "{}: reads back different from what was written",
                out.join(p).display()
            ));
        }
    }
    println!(
        "wrote {} ({} files, {:.1} kB); pc {}",
        out.display(),
        c.files.len(),
        bytes as f64 / 1e3,
        fe_import::emit::pc_path(&c.car)
    );
    if c.gate.hard > 0 {
        return Err(format!(
            "{} hard lint failures (written anyway: --allow-lint-failures)",
            c.gate.hard
        ));
    }
    Ok(())
}
