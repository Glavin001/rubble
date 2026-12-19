"""Build an offline gallery from CPU recordings. See docs/integration-baselines.md."""
import argparse
from html import escape
import json
from pathlib import Path
import shutil


def read(folder, name):
    return json.loads((folder / name).read_text())


def cards(args):
    if args.both:
        run = read(args.both, 'both_street.json')
        donors = {tuple(r[2]) for r in run['donors'] if r[0] == 2}
        t = run['hit'][2] * run['dt'] * 1000
        yield ("B8-both", args.both, "both.html", "middle", "Two five-storey buildings",
               "Which pieces hit the floor first?",
               f'{run["peak"]:,} active bodies at peak · 10,000 required',
               f'<a href="B8-both/both.html?ms={t:.2f}">First deck impact at {t:.2f} ms</a> · '
               f'Pink rings mark {len(donors)} pieces of B. Compare the <a href="B8-both/both.html?trial=1">light control</a>. '
               f'Contact loss {run["frames"][-1]["loss"]:,.1f} J against {run["budget"]:,.1f} J. '
               'Check the release time against the first millimetre of deck motion.')
    if args.impact:
        runs = read(args.impact, 'impact.json')
        released = sum(r["release"] is not None for r in runs)
        failed = sum(r["gain"] > .0001 for r in runs)
        yield ("V6-impact", args.impact, "index.html", "middle", "Kit windows",
               "Does the window stay open after recoil?",
               f'{released} releases · {failed} of {len(runs)} gain screens failed · loss unverified',
               'Compare the 5 kg strike at 50 and 100 km/h. Follow the second 5 g probe through '
               'the opening, then try the laminated windscreen. The strain graph shows why the '
               'window must remember that it broke even after the frame unloads.')
    if args.tear:
        trial = read(args.tear, "trial.json")
        lanes = trial["lanes"]
        end = min(len(r["frames"]) for r in lanes) - 1
        yield ("V7-tear", args.tear, "index.html", "end", "Uniform sheet",
               "Does the tear follow the punch?",
               f'{trial["speed"]:g} m/s · last common pose {end * trial["step_ms"]:g} ms',
               'Compare the two impact points on identical stock. Use Historical 5% and First tear to '
               'separate contact loss from local rupture. '
               f'Runs stopped before completion · {sum(r["stop"] is not None for r in lanes)} of {len(lanes)}.')
    if args.door:
        a, b = read(args.door, "paired.json")[0]
        def speed(r):
            return r["frames"][32]["particles"][0]["speed"]
        yield ("V6-door", args.door, "index.html", "middle", "Side glass", "The same tap before and after",
               f'Left door at 16 ms · {speed(a):+.2f} → {speed(b):+.2f} m/s along the outward axis',
               f'Compare the yellow point at 10 and 16 ms. Net work at 90 ms changes '
               f'from {a["work"]:.3f} to {b["work"]:.5f} J. Select Right door in the replay for the mirror test.')
    if args.contact:
        frames = [json.loads(line) for line in (args.contact / "bound.jsonl").read_text().splitlines()]
        rigid = sum(g["work"] for f in frames for g in f["contact"]["groups"])
        yield ("V8-work", args.contact, "index.html", "end", "Opening pair", "Where does the impact energy go?",
               f'Rigid groups remove {-rigid/1000:.2f} kJ of {-frames[-1]["work"]/1000:.2f} kJ lost to contact',
               'Watch the yellow nodes move together. Each arrow shows the horizontal velocity change '
               'during one projection. Open Whole cars to check for groups behind the front ends. '
               f'Loss at 18 ms · {-100 * frames[-1]["work"]/frames[0]["incident"]:.2f}% (loss unverified).')

    if args.refined:
        frames = [json.loads(line) for line in (args.refined / "bound.jsonl").read_text().splitlines()]
        if not all(f["refined"] for f in frames):
            raise ValueError("expected refined V8-17 data")
        first = next((f for f in frames if f["hits"]), None)
        yield ("V8-refined", args.refined, "index.html", "middle", "Two-car experiment", "Can the surfaces still cross?",
               f'{-100*frames[-1]["work"]/frames[0]["incident"]:.2f}% loss · '
               f'{sum(bool(f["hits"]) for f in frames)} of 36 steps with cuts',
               (f'First cut at {first["step"]/2:g} ms. The inset shows the two ends of a crossing edge. '
                if first else 'No cuts in these samples. ') +
               'Compare the moving skin with and without direct refinement and higher precision.')

    if args.skin:
        def totals(name):
            frames = [json.loads(line) for line in (args.skin / (name + ".jsonl")).read_text().splitlines()]
            return sum(len(r["hits"]) for r in frames), -100 * frames[-1]["work"] / frames[-1]["incident"]
        a, b, c = map(totals, ("entry", "normal", "bound"))
        yield ("V8-skin", args.skin, "index.html", "middle", "Two-car diagnostic", "First sheet release",
               f'Directed cuts in 18 ms · {a[0]} original · {b[0]} normal · {c[0]} with sheet binding',
               'Choose First release. The white square follows the same front corner. The lower view '
               'slices through one orange edge and the other sedan’s blue triangle. '
               f'Contact removes {c[1]:.2f}% in the combined experiment. Loss remains unverified.')

    if args.masonry:
        run = read(args.masonry, "facing.json")
        refined = read(args.masonry, "refined.json")
        yield ("B8-masonry", args.masonry, "masonry.html", "end", "Street with masonry", "Where the rebound loses energy",
               f'{run["peak"]:,} active bodies at peak · {run["facing"]["peak_moving"]} moving masonry blocks',
               'Follow the red blocks, then watch the lowest deck hit the foundation. '
               f'Loss at 20 µs is {run["frames"][-1]["loss"]:,.0f} J and at 10 µs '
               f'{refined["frames"][-1]["loss"]:,.0f} J against a {run["budget"]:,.1f} J limit. '
               + ('<a href="B8-masonry/masonry.html?largest">Largest crush</a> · ' if run.get("footprints") else '')
               + '<a href="B8-masonry/masonry.html?trial=2">Light control</a>')

    if args.glass:
        runs = read(args.glass, "stock.json")
        windscreen = next(r for r in runs if r["pane"] == "glass_windshield_c" and r["spring"] and not r["miss"])
        gap = windscreen["frames"][32]["particles"][0]["outer_gap"]
        yield ("V6", args.glass, "index.html", "middle", "Exported kit glazing", "Does the pane stop both probes?",
               f'Windscreen · signed gap at 16 ms {gap * 1000:+.2f} mm · {len(runs)} trials',
               'A negative gap puts the first tip behind the outer face. Compare the free point, '
               'spring tool and high miss. These runs test intact glass. '
               f'Pane releases recorded in {sum(r["broken"] is not None for r in runs)} trials.')

    if args.crossover:
        runs = {r["name"]: r for r in read(args.crossover, "results.json")}
        weak, strong = runs["weak"], runs["strong"]
        def late(run):
            return len(run["samples"][-1]["late"])
        def work(run):
            return -100 * run["samples"][-1]["work"] / run["incident"]
        second = weak["second"]
        exchange = ''
        if (args.crossover / 'weak-exchange.jsonl').is_file():
            exchange = (' Inspect impulses · <a href="X1-bay/weak-exchange.jsonl" download>Weak ↓</a>'
                        ' · <a href="X1-bay/strong-exchange.jsonl" download>Strong ↓</a>')
        event = "No secondary strike" if second is None else f'Canopy strike at {second/2:g} ms'
        yield ("X1-bay", args.crossover, "index.html", "end", "Coupled bay", "Does the canopy hit back?",
               f'{event} · {late(weak)} vs {late(strong)} late beam changes',
               f'Compare the same sedan strike with weak and strong brackets. Contact loss '
               f'is {work(weak):.2f}% and {work(strong):.2f}% (loss unverified). '
               'This bay uses beams for the canopy. Multi-storey rigid coupling remains open.' + exchange)

    if args.cascade:
        run = read(args.cascade, "cascade.json")
        floors = sum(t > 0 for t in run["release"][2:5])
        failures = [name for name in ("cascade", "light", "reinforced", "miss")
                    if not read(args.cascade, name + ".json")["energy_ok"]]
        status = "Failed energy checks · " + ", ".join(failures) if failures else "All four energy checks pass"
        earlier = ""
        if args.original:
            prior = read(args.original, "cascade.json")
            earlier = (f' <a href="B7-B8/original/scene.html">Original rebound</a>'
                       f' · {prior["frames"][-1]["loss"]:,.1f} J.')
        yield ("B7-B8", args.cascade, "scene.html", "middle", "Coupled street", "One strike across two buildings",
               f'{floors} decks released · {run["peak"]:,} active bodies at peak · 10,000 required',
               'Follow the wall from A into B. Switch to reinforced supports to isolate the cascade. '
               f'Final loss {run["frames"][-1]["loss"]:,.1f} J against a {run["budget"]:,.1f} J limit. '
               f'{status}.' + earlier)

    cars = read(args.cars, "summary.json")
    loss = -100 * cars["contact_work_j"] / cars["incident_j"]
    skin = "Offset surfaces unaudited."
    if (args.cars / "offset-crossings.json").is_file():
        audit = read(args.cars, "offset-crossings.json")
        skin = (f'Offset surfaces cross in {audit["crossed_samples"]} of {audit["samples"]} samples. '
                '<a href="V8/offset-crossings.json" download>Data ↓</a>')
        if audit["first"]:
            skin += (' <a href="V8/index.html#first">First cut</a> · '
                     '<a href="V8/index.html#largest">Largest straddle</a>.')
    yield ("V8", args.cars, "index.html", "end", cars.get("design", "Legacy procedural sedan"), "Eight-car pileup",
           f'{len(cars["participants"])} cars involved by {max((h[0] for h in cars["hits"]), default=0)/2:g} ms · '
           f'{loss:.2f}% contact loss · unverified',
           f'{cars["crossed_steps"]} steps with structural crossings. {skin} '
           f'Peak contact gain in one step {cars["peak_gain_j"]:.2f} J.')

    runs = read(args.buildings, "two_buildings.json")
    peak = max(sum(map(len, ids)) for _, ids, _ in runs[0]["active"])
    yield ("B8", args.buildings, "scene.html", "middle", "Street transfer", "Across two buildings",
           f'Two five-storey frames · {peak:,} active bodies at peak in the first shot',
           "Follow the released wall across the street and check the route after impact. "
           "Switch the interactive replay to a miss. The scale target is 10,000 active bodies.")

    held = {r["name"]: sum(r["frames"][-1]["held"]) for r in read(args.floors, "storeys.json")}
    yield ("B7", args.floors, "index.html", "end", "Reduced bay", "A falling floor loads the next",
           f'Floors held out of three · infill {held["infill"]} · middle cut {held["partial"]} · top cut {held["critical"]}',
           "Compare three cuts in one bay with 80 mm gaps. Frames concentrate around load transfers. "
           "This cascade runs separately from the street scene.")

    support = read(args.support, "film.json")
    def result(key):
        t = support[key]["release"]
        return "held" if t is None else f"released at {t} µs"
    yield ("X1", args.support, "index.html", "end", "Component controls", "Support failure and panel damage",
           f'Weak support {result("weak")} · strong support {result("strong")}',
           "Compare matched rail strikes. The panel on the right receives an independent impact. "
           "Use this to isolate the two responses before inspecting the coupled bay.")


def build(args):
    parts = []
    data = {"V7-tear": ["trial.json"], "B8-both": ["both_street.json", "both_light.json"], "V6-impact": ["impact.json"],
            "V6-door": ["paired.json"], "V8-refined": ["bound.jsonl"],
            "V8-work": ["bound.jsonl"], "V8-skin": ["entry.jsonl", "normal.jsonl", "bound.jsonl"], "V6": ["stock.json"],
            "B8-masonry": ["facing.json", "refined.json", "light_facing.json"],
            "B8": ["two_buildings.json"], "X1": ["film.json"], "X1-bay": ["results.json"],
            "B7-B8": ["cascade.json", "light.json", "reinforced.json", "miss.json"],
            "V8": ["summary.json"]}
    if (args.cars / "offset-crossings.json").is_file():
        data["V8"].append("offset-crossings.json")
    if args.crossover and (args.crossover / "weak-exchange.jsonl").is_file():
        data["X1-bay"].extend(["weak-exchange.jsonl", "strong-exchange.jsonl"])
    earlier = {"V6": args.original_glass, "B8-masonry": args.original_masonry}
    # Lead with integrated scenarios. Keep per-mechanism diagnostics below them.
    order = ("B8-both", "V8", "X1-bay", "B7-B8")
    for key, folder, page, still, scope, title, metric, note in sorted(
            cards(args), key=lambda c: order.index(c[0]) if c[0] in order else len(order)):
        target = args.output / key
        target.mkdir(parents=True)
        if prior := earlier.get(key):
            (target / "original").mkdir()
            for name in (page, "replay.mp4", *data[key]):
                shutil.copyfile(prior / name, target / "original" / name)
            note += (f' Earlier run · <a href="{key}/original/{page}">Explore</a> · '
                     f'<a href="{key}/original/replay.mp4">Watch</a>')
            if key == "V6":
                for source, dest in ((folder, target), (prior, target / "original")):
                    shutil.copyfile(source / "contact-16.png", dest / "contact-16.png")
                still = "contact-16"
                note += ('<br>16 ms · <a href="V6/original/contact-16.png">Before</a> · '
                         '<a href="V6/contact-16.png">After</a>')
        if key == "B7-B8" and args.original:
            (target / "original").mkdir()
            for name in (page, "replay.mp4", *data[key]):
                shutil.copyfile(args.original / name, target / "original" / name)
        for name in (page, "replay.mp4", "start.png", "middle.png", "end.png", *data.get(key, [])):
            if not (folder / name).stat().st_size:
                raise ValueError(f"Empty capture {folder / name}")
            shutil.copyfile(folder / name, target / name)
        parts.append(f"""<article id="{key}">
<small>{key} &nbsp; / &nbsp; {scope}</small><h2>{title}</h2>
<video controls playsinline preload="none" aria-label="{title}"
  poster="{key}/{still}.png" src="{key}/replay.mp4"></video>
<b>{escape(metric)}</b><p>{note}</p>
<nav><a href="{key}/{page}">Explore replay ↗</a>
<a href="{key}/replay.mp4" download="{key}.mp4">MP4 ↓</a>
<a href="{key}/start.png">Start</a><a href="{key}/middle.png">Middle</a>
<a href="{key}/end.png">End</a></nav></article>""")
    source = Path(__file__).with_name("baselines.html").read_text()
    (args.output / "index.html").write_text(source.replace("<!--cards-->", "\n".join(parts)))
    print(args.output / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for option in ("cars", "buildings", "floors", "support"):
        parser.add_argument("--" + option, type=Path, required=True)
    for option in ("cascade", "crossover", "original", "masonry", "skin", "glass", "contact", "original-glass", "original-masonry",
                   "door", "refined", "both", "impact", "tear"):
        parser.add_argument("--" + option, type=Path)
    build(parser.parse_args())
