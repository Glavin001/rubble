"""Read the ranked v1 integration graph directly from the published roadmap."""
from graphlib import TopologicalSorter
import re

from contracts import CHECKS
from cpu import ENGINE


def graph(text):
    rows = re.findall(r"^\| (\d+) · (\w+) \|", text.split("## Below the line")[0], re.M)
    if [int(rank) for rank,_ in rows] != list(range(1,len(CHECKS)+1)):
        raise ValueError("missing or duplicate roadmap rank")
    inbound = {row: [] for _, row in rows}
    outbound = {row: [] for row in inbound}
    if inbound.keys() != CHECKS.keys():
        raise ValueError("ranked rows and checks disagree")
    body = text.split("### Parallel work and dependencies\n")[1].split(
        "```mermaid\nflowchart TD\n")[1].split("```")[0]
    labels = re.findall(r'(\w+)\["(\d+) · (\w+) [^"]+"\]', body)
    if sorted((rank,key) for key,rank,name in labels if key == name) != sorted(rows):
        raise ValueError("graph labels and ranks disagree")
    # The supported notation is one or more sources, then one destination.
    for edge in re.sub(r'\["[^"]+"\]', '', body).strip().splitlines():
        parents, target = edge.strip().split(" --> ")
        for source in parents.split(" & "):
            if source not in inbound or target not in inbound or source in inbound[target]:
                raise ValueError(f"unknown or duplicate dependency {edge}")
            inbound[target].append(source)
            outbound[source].append(target)
    TopologicalSorter(inbound).prepare()
    if [k for k in outbound if not outbound[k]] != ["G2"]:
        raise ValueError("every row must feed the release check")
    return inbound, outbound


def current_task():
    """Surface independent diagnosis separately from integration dependencies."""
    text = (ENGINE.parent / "ROADMAP.md").read_text()
    section = text.split("## Start here\n")[1].split("\n## ")[0]
    title, commands, _ = section.split("```", 2)
    row = title.strip().removeprefix("**").split(" · ")[0]
    if row not in CHECKS or not commands.startswith("sh\n"):
        raise ValueError("Start here needs a roadmap ID and a shell command")
    return row, title.strip().replace("**", "") + "\n" + commands[3:].strip()


def handoff(row):
    incoming, outgoing = graph((ENGINE.parent / "ROADMAP.md").read_text())
    parents = ", ".join(incoming[row]) or "Independent fixture"
    children = ", ".join(outgoing[row]) or "Release review"
    return f"Integration inputs · {parents}\nShare evidence with · {children}"


if __name__ == "__main__":
    incoming, _ = graph((ENGINE.parent / "ROADMAP.md").read_text())
    remaining = set(incoming)
    while remaining:
        group = [key for key in incoming if key in remaining and remaining.isdisjoint(incoming[key])]
        print("  ".join(group))
        remaining.difference_update(group)
