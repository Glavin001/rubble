//! `fracture_host`'s CPU checks: banks, grids, the entries loaded.
use super::*;

fn dev(ptr: u64, bytes: u64) -> DevBuf {
    DevBuf { ptr, bytes }
}

/// Each field takes its binding's pointer; a structured buffer's count is its words.
#[test]
fn a_bank_is_its_bindings_pointers() {
    let binds = [(0, 8, 0), (8, 16, 3), (24, 16, 1)];
    let src = |b: u32| Some(dev(0x1000 * (b as u64 + 1), 64 * (b as u64 + 1)));
    let bank = fill_bank(40, &binds, &src).expect("a bank");
    let word = |o: usize| u64::from_le_bytes(bank[o..o + 8].try_into().unwrap());
    assert_eq!(word(0), 0x1000);
    assert_eq!((word(8), word(16)), (0x4000, 64));
    assert_eq!((word(24), word(32)), (0x2000, 32));
    assert!(fill_bank(40, &[(0, 8, 9)], &|_| None).is_err());
    assert!(fill_bank(16, &[(8, 16, 0)], &src).is_err());
}

/// The wgpu host's grids: `ceil(items / workgroup)` (one at least), rows along x then y.
#[test]
fn grids_are_the_wgpu_host_s() {
    let d = |items| Cmd::Dispatch {
        module: Module::Fracture,
        entry: "fr_loads",
        items,
    };
    assert_eq!(grid(&d(0), [64, 1, 1]), Some((1, 1, 1)));
    assert_eq!(grid(&d(64), [64, 1, 1]), Some((1, 1, 1)));
    assert_eq!(grid(&d(65), [64, 1, 1]), Some((2, 1, 1)));
    assert_eq!(grid(&d(1000), [256, 1, 1]), Some((4, 1, 1)));
    let rows = |groups| Cmd::DispatchRows {
        module: Module::Fracture,
        entry: "fr_il_run",
        groups,
        row: plan::RUN_ROW,
    };
    assert_eq!(grid(&rows(0), [64, 1, 1]), Some((1, 1, 1)));
    assert_eq!(grid(&rows(70_000), [64, 1, 1]), Some((65_535, 2, 1)));
    assert_eq!(
        grid(
            &Cmd::Groups {
                module: Module::Coupling,
                entry: "ingest_gate",
                groups: 3
            },
            [64, 1, 1]
        ),
        Some((3, 1, 1))
    );
    assert_eq!(
        grid(
            &Cmd::Pass {
                label: None,
                stamp: None
            },
            [64, 1, 1]
        ),
        None
    );
}

/// The stage loads every entry its lists launch, in the bank each is launched with.
#[test]
fn the_stage_loads_what_its_lists_launch() {
    let loaded: std::collections::HashSet<(Module, &str, Variant)> = stage_entries(None)
        .into_iter()
        .flat_map(|(m, es)| {
            es.into_iter()
                .flat_map(move |(e, vs)| vs.into_iter().map(move |v| (m, e, v)))
        })
        .collect();
    let d = Dims {
        max_rows: 4096,
        max_substeps: 2,
        max_bodies: 1000,
        chunk_count: 500,
    };
    let mut lists = vec![
        plan::frame(&plan::FrameOpts {
            gated: false,
            chunks: 10,
            bonds: 20,
            bodies: 10,
            table_chunks: 10,
            crush: true,
            crush_loads_quiet: true,
            solver: false,
            load_path: Some(4),
            strike: plan::Strike::Analytic,
            response: true,
            shots: 2,
            stress_view: true,
            force_view: true,
            events: true,
            host_breaks: 3,
            timed: false,
            split: true,
            host: stress_layout::host_events::HostOpts {
                dirty: 1,
                removed: 1,
                cut: 2,
                loads: true,
            },
        }),
        plan::contact_fracture(&plan::ContactOpts {
            events: true,
            rows_word: 0,
            load_path: false,
            analytic: true,
            response: false,
            plug: false,
            window: 0,
            timed: false,
            split: true,
        }),
        // The load path's verdict with the strike's response and its through-member plug.
        plan::contact_fracture(&plan::ContactOpts {
            events: false,
            rows_word: 0,
            load_path: true,
            analytic: false,
            response: true,
            plug: true,
            window: 0,
            timed: false,
            split: true,
        }),
        plan::ingest::substep(&d, 0, 0, 0.01, false),
        plan::ingest::substep(&d, 0, 0, 0.01, true),
        plan::ingest::begin_frame_active(&d),
        plan::ingest::merge(&d, 100, None),
    ];
    lists.push(plan::contact_fracture(&plan::ContactOpts {
        events: true,
        rows_word: 0,
        load_path: true,
        analytic: false,
        response: false,
        plug: false,
        window: 12,
        timed: false,
        split: true,
    }));
    lists.push(plan::split_only(true, 1, Some(true), 10, 20, true));
    for list in &lists {
        for c in list {
            let (m, e, v) = match *c {
                Cmd::Dispatch { module, entry, .. }
                | Cmd::DispatchRows { module, entry, .. }
                | Cmd::Groups { module, entry, .. } => (module, entry, Variant::Base),
                Cmd::Indirect {
                    module,
                    entry,
                    scan,
                    ..
                } => (
                    module,
                    entry,
                    scan.map_or(Variant::Base, Variant::of_scan),
                ),
                _ => continue,
            };
            assert!(
                loaded.contains(&(m, e, v)),
                "{}.{e} ({v:?}) is launched and not loaded",
                m.name()
            );
        }
    }
    for c in plan::ingest::merge(&d, 100, Some(plan::arg::Q_CHUNKS as u32)) {
        if let Cmd::Indirect { module, entry, .. } | Cmd::Groups { module, entry, .. } = c {
            assert!(
                loaded.contains(&(module, entry, Variant::Gated)),
                "{entry} gated"
            );
        }
    }
}

/// Every global of every entry the stage launches, in each bank, resolves to a buffer
/// through the helpers' binding tables (each buffer at its own address).
#[test]
fn every_bank_resolves() {
    let mut at = 0u64;
    let mut next = |bytes: u64| {
        at += 0x1_0000;
        dev(at, bytes)
    };
    let fracture = setup::Buffer::ALL.iter().map(|_| next(256)).collect();
    let log = log_setup::Buffer::ALL.iter().map(|_| next(256)).collect();
    let ingest = ingest_setup::Buffer::ALL
        .iter()
        .map(|_| next(256))
        .collect();
    let b = Buffers {
        fracture,
        log,
        ingest,
        ingest_params: next(32),
        engine: Engine {
            bodies: next(1024),
            colliders: next(1024),
            contacts: next(1024),
            counters: next(64),
            scratch: next(1024),
        },
        solver: None,
    };
    let banks = b.banks(None).expect("every bank");
    // 112 fracture entries (6 of them the host's events', 5 the strike's plug), the strike
    // window's 27 (its substep in 6 banks) and 3 more for the free slots' scan, 3 log, and
    // every ingest entry twice, gated and not (17, with the wheels' loads, `ingest_wheels`).
    assert_eq!(banks, 112 + 26 + 6 + 3 + 3 + 34);
    // The free slots' scan and the gated ingest take their own buffer in that slot.
    let scan = setup::BINDINGS
        .iter()
        .position(|&x| x == setup::Bind::Scan)
        .unwrap() as u32;
    assert_ne!(
        b.source(Module::Fracture, Variant::Base, scan),
        b.source(Module::Fracture, Variant::ScanFree, scan)
    );
    let gate = ingest_setup::BINDINGS
        .iter()
        .position(|&x| x == ingest_setup::Bind::Gate)
        .unwrap() as u32;
    assert_eq!(
        b.source(Module::Coupling, Variant::Gated, gate),
        Some(b.own(setup::Buffer::Sizes))
    );
    assert_eq!(
        b.source(Module::Coupling, Variant::Base, gate),
        Some(b.ingest_own(ingest_setup::Buffer::NoGate))
    );
    // With the stress solver (the native solve, its wide path and the crush virial), every
    // entry of its frame's list resolves too; the host-path solve without the native
    // solve's buffers.
    let mut with = b.clone();
    with.solver = Some(
        solver_setup::Buffer::ALL
            .iter()
            .map(|_| Some(next(256)))
            .collect(),
    );
    let native = plan::solver::Opts {
        nodes: 100,
        bonds: 200,
        native: true,
        iterations: 4,
        virial: true,
        stress_view: true,
        wide: true,
    };
    let n = with.banks(Some(&native)).expect("the solver's banks");
    assert!(n > banks, "{n} banks with the solver");
    let host_path: Vec<Option<DevBuf>> = solver_setup::Buffer::ALL
        .iter()
        .map(|&x| {
            (!matches!(
                x,
                solver_setup::Buffer::Motion
                    | solver_setup::Buffer::Wide
                    | solver_setup::Buffer::WideMeta
                    | solver_setup::Buffer::WideDispatch
            ))
            .then(|| dev(0x9_0000, 256))
        })
        .collect();
    with.solver = Some(host_path);
    with.banks(Some(&plan::solver::Opts {
        native: false,
        ..native
    }))
    .expect("the host path's banks");
    assert!(
        with.banks(Some(&native)).is_err(),
        "the native solve without its buffers"
    );
}

/// No stress kernel asks a structured buffer for its count, so the count written after
/// each pointer ([`fill_bank`]) cannot change a result.
#[test]
fn no_kernel_reads_a_buffer_count() {
    let dir = concat!(env!("OUT_DIR"), "/cuda_fracture");
    let mut seen = 0;
    for e in std::fs::read_dir(dir).expect("the build's CUDA sources") {
        let path = e.expect("an entry").path();
        if path.extension().is_some_and(|x| x == "cu") {
            let text = std::fs::read_to_string(&path).expect("a CUDA source");
            assert!(
                !text.contains(".count") && !text.contains("GetDimensions"),
                "{}: reads a buffer's count",
                path.display()
            );
            seen += 1;
        }
    }
    assert_eq!(seen, CUDA_FRACTURE_KERNELS.len());
}
