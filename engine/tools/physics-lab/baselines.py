"""Build an offline gallery from CPU recordings. See docs/integration-baselines.md."""
import argparse
from html import escape
import json
from pathlib import Path
import shutil


def read(folder, name):
    return json.loads((folder / name).read_text())


def cards(args):
    if args.crossover:
        runs = {r["name"]: r for r in read(args.crossover, "results.json")}
        weak, strong = runs["weak"], runs["strong"]
        def late(run):
            return len(run["samples"][-1]["late"])
        def work(run):
            return -100 * run["samples"][-1]["work"] / run["incident"]
        second = weak["second"]
        event = "No secondary strike" if second is None else f'Canopy strike at {second/2:g} ms'
        yield ("X1-bay", args.crossover, "index.html", "end", "Coupled bay", "The canopy hits back",
               f'{event} · {late(weak)} vs {late(strong)} late beam changes',
               f'Compare the same sedan strike with weak and strong brackets. Contact loss '
               f'is {work(weak):.2f}% and {work(strong):.2f}% against a 5% limit. '
               'This bay uses beams for the canopy. Multi-storey rigid coupling remains open.')

    if args.cascade:
        run = read(args.cascade, "cascade.json")
        floors = sum(t > 0 for t in run["release"][2:5])
        yield ("B7-B8", args.cascade, "scene.html", "middle", "Coupled street", "One strike across two buildings",
               f'{floors} decks released · {run["peak"]:,} active bodies at peak · 10,000 required',
               'Follow the wall from A into B. Switch to reinforced supports to isolate the cascade. '
               f'Final energy loss {run["frames"][-1]["loss"]:,.1f} J against a {run["budget"]:,.1f} J limit.')

    cars = read(args.cars, "summary.json")
    loss = -100 * cars["contact_work_j"] / cars["incident_j"]
    skin = "Offset surfaces unaudited."
    if (args.cars / "offset-crossings.json").is_file():
        audit = read(args.cars, "offset-crossings.json")
        skin = (f'Offset surfaces cross in {audit["crossed_samples"]} of {audit["samples"]} samples. '
                '<a href="V8/offset-crossings.json">Inspect cuts ↓</a>')
    yield ("V8", args.cars, "index.html", "end", "Live chain", "Eight-car pileup",
           f'{len(cars["participants"])} cars involved by {cars["recorded_step"]/2:g} ms · '
           f'{loss:.2f}% contact loss · 5% limit',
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
    data = {"B8": ["two_buildings.json"], "X1": ["film.json"], "X1-bay": ["results.json"],
            "B7-B8": ["cascade.json", "light.json", "reinforced.json", "miss.json"],
            "V8": ["summary.json"]}
    if (args.cars / "offset-crossings.json").is_file():
        data["V8"].append("offset-crossings.json")
    for key, folder, page, still, scope, title, metric, note in cards(args):
        target = args.output / key
        target.mkdir(parents=True)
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
    for option in ("cascade", "crossover"):
        parser.add_argument("--" + option, type=Path)
    build(parser.parse_args())
