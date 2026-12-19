"""Read-only work board with links to the local CPU recordings."""
from html import escape
import json
import os
import re
from urllib.parse import quote

from assignment import brief
from dependencies import current_task
from cpu import ENGINE
from replays import title_for
from queue_graph import diagram


def write(path, folders, groups):
    def link(file, text):
        url = quote(os.path.relpath(file, path.parent))
        return f'<a href="{url}">{escape(text)}</a>'

    sources = {}
    for folder in folders:
        revision, _, *changes = (folder/"revision.txt").read_text().splitlines()
        stamp = revision[:10]+(" · dirty" if changes else "")
        for row, checks in json.loads((folder/"results.json").read_text()).items():
            links = []
            details = []
            for check in checks:
                if check["status"] in ("ERROR","FAIL"):
                    details.extend(check["details"])
                log = check.get("log", "")
                if not re.fullmatch(row+r"-[\w-]+\.log", log):
                    continue
                page = folder/log[:-4]/"index.html"
                if page.exists():
                    title, _ = title_for(check["test"], log[:-4])
                    links.append(link(page, title))
            sources[row] = (links, details, link(folder/"results.json","Results")+
                            " · "+link(folder/"revision.txt",stamp))

    names = dict(re.findall(r'^\| \d+ · (\w+) \| \*\*([^*]+)\*\*',
                            (ENGINE.parent/"ROADMAP.md").read_text(), re.M))
    body = []
    for heading, entries in groups.items():
        body.append(f'<h2>{escape(heading)} <small>/{len(entries)}</small></h2><section>')
        for rank, row, result, action in entries:
            links, issues, source = sources.get(row, ([], [], "No recording"))
            task = escape(action)
            if heading=="Waiting on evidence":
                task = "Needs "+" · ".join(f'<a href="#{p}">{p}</a>' for p in action.split(", "))
            # Show a measured failure ahead of a bare Rust panic location.
            issues.sort(key=lambda item: "panicked at" in item)
            reason = f'<p class="FAIL">{escape(issues[0])}</p>' if issues else ""
            extra = "\n".join(issues[1:])
            text = brief(row) + ("\n\nOther failures\n"+extra if extra else "")
            body.append(f"""<article id="{row}">
<header><strong>{rank:02} &nbsp; {row}</strong><b class="{result}">{result}</b></header>
<h3>{escape(names.get(row,row))}</h3><p>{task}</p>{reason}
<nav>{''.join(links)}</nav><details><summary>Assignment and checks</summary>
<pre>{escape(text)}</pre></details><footer>{source}</footer></article>""")
        body.append('</section>')
    with path.open("x") as page:
        page.write("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rubble · Parallel CPU work</title><style>
body{background:#eef4f4;color:#15343b;font:16px/1.48 system-ui;max-width:1240px;margin:4% auto;padding:0 4%}
small,footer{color:#506e75;font-weight:500}h1,h2,h3{line-height:1.2;margin:.6em 0}
h2{margin-top:1.6em}section{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr))}
article{background:white;border-radius:16px;border:1px solid #d6e3e3;padding:22px;display:flex;flex-direction:column;min-width:0;overflow-wrap:anywhere}
article:target{outline:3px solid #018475}header{display:flex;justify-content:space-between;color:#43656b}
.FAIL,.ERROR{color:#a13523}.PASS{color:#007359}.UNVERIFIED,.MISSING,.RERUN{color:#935900}
a{color:#00695f;text-underline-offset:3px}p{margin:.3em 0 .8em}nav{display:grid;gap:7px;margin-top:auto}
summary{cursor:pointer;font-weight:600}details{margin:1em 0}article:has(details[open]){grid-column:1/-1}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px}
footer{border-top:1px solid #e1e9ea;padding-top:12px;font-size:14px}
</style><main id="cpu-queue"><small>RUBBLE · V1 ROADMAP</small><h1>Destruction test assignments</h1>
<p>Start independent assignments in rank order. Select an upstream ID to find the work it depends on.
A pass covers the recorded CPU scene only. Runs can span different revisions and local edits.</p>""")
        page.write("<h2>Independent assignment from ROADMAP.md</h2><pre>" +
                   escape(current_task()[1]) + "</pre>")
        page.write(diagram((ENGINE.parent/"ROADMAP.md").read_text(), groups))
        page.write("".join(body)+"</main></html>")
