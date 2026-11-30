#!/usr/bin/env python3
"""A census of every downloaded finite-element vehicle model: does the reader read it, and
what is in it.

    python3 -I engine/tools/fe-import/fe_census.py ROOT [ROOT ...] --out OUT_DIR [--jobs 4]

Each ROOT is a folder of models (`<id>/model/...`, as `fetch_models.py` writes) or one model's
folder. For every run deck found (a file named `combine.k[ey]` in any case; else, where a
model has none, its largest `.k`/`.key`/`.dyn` file) it runs `lsdyna_deck.Deck.read` and
records: element, part and node counts, the unit system (from the densest common steel's
density), material models by parts, connection counts, the keywords present that the reader
does not interpret (it counts them and moves on), and, where the read fails, the error.

Writes OUT_DIR/census.json and OUT_DIR/census.md. Reads the decks only (untrusted data); a
deck is never executed. Standard library only.
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lsdyna_deck  # noqa: E402

DECK_EXT = (".k", ".key", ".dyn")
# What `Deck._flush` and `_element_line` interpret (by prefix); everything else is only counted.
READ = ("*KEYWORD", "*END", "*TITLE", "*COMMENT", "*NODE", "*ELEMENT_SHELL", "*ELEMENT_SOLID", "*ELEMENT_BEAM", "*ELEMENT_DISCRETE", "*ELEMENT_MASS", "*PARAMETER", "*INCLUDE", "*DEFINE_TRANSFORMATION", "*PART", "*SECTION_", "*MAT_", "*DEFINE_CURVE", "*CONSTRAINED_SPOTWELD", "*CONSTRAINED_NODAL_RIGID_BODY", "*CONSTRAINED_EXTRA_NODES_SET", "*CONSTRAINED_RIGID_BODIES", "*SET_NODE_LIST", "*SET_PART_LIST")
# Read as far as a full conversion needs today (materials: card 1 only for these).
MAT_FULL = ("PIECEWISE_LINEAR_PLASTICITY", "MODIFIED_PIECEWISE_LINEAR_PLASTICITY", "ELASTIC", "RIGID", "NULL", "SPOTWELD", "LOW_DENSITY_FOAM", "BLATZ-KO_RUBBER", "SPRING_ELASTIC", "DAMPER_VISCOUS", "SPRING_NONLINEAR_ELASTIC")


def run_decks(model_dir):
    """The run decks under one model's folder: every `combine.*`, else the largest deck."""
    decks, largest = [], (0, None)
    for d, _, fs in os.walk(model_dir):
        for f in fs:
            p = os.path.join(d, f)
            low = f.lower()
            if not low.endswith(DECK_EXT):
                continue
            if low.startswith("combine"):
                decks.append(p)
            size = os.path.getsize(p)
            if size > largest[0]:
                largest = (size, p)
    if decks:
        return sorted(decks)
    return [largest[1]] if largest[1] else []


def units(steel_density):
    if steel_density is None:
        return "?"
    for name, v in (("t, mm, s, N", 7.85e-9), ("kg, mm, ms, kN", 7.85e-6), ("kg, m, s, N", 7850.0), ("g, mm, ms, N", 7.85e-3)):
        if 0.9 * v < steel_density < 1.12 * v:
            return name
    return f"? (steel density {steel_density:g})"


def census(label, path):
    t0 = time.time()
    row = {"model": label, "deck": path, "deck_mb": round(sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(os.path.dirname(path)) for f in fs if f.lower().endswith(DECK_EXT)) / 1e6, 1)}
    deck = lsdyna_deck.Deck()
    try:
        deck.read(path)
        row["read"] = "ok"
    except Exception as e:  # noqa: BLE001 (the census's point: what fails, and where)
        tb = traceback.extract_tb(sys.exc_info()[2])[-1]
        row["read"] = f"FAILED: {type(e).__name__}: {str(e)[:160]} (lsdyna_deck.py:{tb.lineno})"
    veh = {p: d for p, d in deck.parts.items() if d.get("source") == "vehicle"}
    mats = {}
    for d in veh.values():
        m = deck.mats.get(d.get("mid"))
        mats[m["type"] if m else "(material not read)"] = mats.get(m["type"] if m else "(material not read)", 0) + 1
    dens = {}
    for d in veh.values():
        m = deck.mats.get(d.get("mid"))
        if m and m["type"] == "PIECEWISE_LINEAR_PLASTICITY" and isinstance(m.get("ro"), float) and isinstance(m.get("e"), float):
            dens[m["ro"]] = dens.get(m["ro"], 0) + 1
    steel = max(dens, key=dens.get) if dens else None
    counted = {}
    for (src, kw), n in deck.keyword_counts.items():
        if not kw.startswith(READ):
            counted[kw] = counted.get(kw, 0) + n
    row.update(
        files=len(deck.files),
        nodes=len(deck.node_id),
        shells=len(deck.shell_pid),
        solids=len(deck.solid_pid),
        beams=len(deck.beam_pid),
        discrete=len(deck.discrete),
        parts=len(veh),
        units=units(steel),
        materials=dict(sorted(mats.items(), key=lambda kv: -kv[1])),
        materials_not_understood=sorted(t for t in mats if t not in MAT_FULL),
        spotwelds=len(deck.spotwelds),
        nodal_rigid_bodies=len(deck.nrb),
        joints=sum(deck.joints.values()),
        contacts=len(deck.contacts),
        other_elements=getattr(deck, "other_elements", {}),
        keywords_only_counted=dict(sorted(counted.items(), key=lambda kv: -kv[1])),
        seconds=round(time.time() - t0, 1),
    )
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    jobs = []
    for root in a.roots:
        root = os.path.abspath(root)
        models = [root] if os.path.isdir(os.path.join(root, "model")) else sorted(os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d, "model")))
        for m in models:
            decks = run_decks(os.path.join(m, "model"))
            for p in decks:
                rel = os.path.relpath(os.path.dirname(p), os.path.join(m, "model"))
                jobs.append((os.path.basename(m) + ("" if len(decks) == 1 else ": " + rel), p))
    rows = []
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        for row in ex.map(census, [j[0] for j in jobs], [j[1] for j in jobs]):
            print(f"{row['model']}: {row['read'][:90]}; shells {row['shells']:,}, parts {row['parts']}, {row['units']}, {row['seconds']} s", flush=True)
            rows.append(row)
    os.makedirs(a.out, exist_ok=True)
    json.dump(rows, open(os.path.join(a.out, "census.json"), "w"), indent=1)
    md = ["| Model (run deck) | Read | Nodes | Shells | Solids | Beams | Parts | Units | Spot welds | Rigid bodies | Joints | Materials not understood | Keywords only counted (top) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        kw = ", ".join(f"{k[1:]} {n}" for k, n in list(r["keywords_only_counted"].items())[:6])
        md.append(f"| {r['model']} | {r['read'][:70]} | {r['nodes']:,} | {r['shells']:,} | {r['solids']:,} | {r['beams']:,} | {r['parts']} | {r['units']} | {r['spotwelds']:,} | {r['nodal_rigid_bodies']:,} | {r['joints']} | {', '.join(r['materials_not_understood']) or 'none'} | {kw} |")
    open(os.path.join(a.out, "census.md"), "w").write("\n".join(md) + "\n")
    print("wrote", os.path.join(a.out, "census.md"))


if __name__ == "__main__":
    main()
