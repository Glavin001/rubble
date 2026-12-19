"""Build an offline gallery from four CPU recordings. See docs/integration-baselines.md."""
import argparse
from html import escape
import json
from pathlib import Path
import shutil


def read(folder, name):
    return json.loads((folder / name).read_text())


def cards(args):
    cars = read(args.cars, "summary.json")
    loss = -100 * cars["contact_work_j"] / cars["incident_j"]
    yield ("V8", args.cars, "index.html", "end", "Live chain", "Eight-car pileup",
           f'{len(cars["participants"])} cars involved by {cars["recorded_step"]/2:g} ms · '
           f'{loss:.2f}% contact loss · 5% limit',
           "Watch the front pair buckle, then follow the impacts outwards. "
           "The orbit view shows collision surfaces. The crossing counter checks structural geometry only.")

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
           "Linking a complete car, the support and falling debris remains open.")


def build(args):
    parts = []
    for key, folder, page, still, scope, title, metric, note in cards(args):
        target = args.output / key
        target.mkdir(parents=True)
        for name in (page, "replay.mp4", "start.png", "middle.png", "end.png"):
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
    build(parser.parse_args())
