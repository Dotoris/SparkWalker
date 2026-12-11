#!/usr/bin/env python3
"""Draws the result figures as bar charts (no plotting library needed).

Reads results/summary.csv (written by summarize.py) and results/fetch/*.log
(the CPU layout comparison) and writes

  figures/results.html   both figures on one page, light and dark
  figures/perf.svg       throughput against FlexiWalker, per walker and dataset
  figures/ablation.svg   our optimizations stacked on top of FlexiWalker

"FlexiWalker" is the original GPU kernel (the base configuration's GPU run).
"""
import csv
import glob
import html
import math
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = ["com-youtube", "cit-Patents", "soc-LiveJournal1", "com-orkut",
            "eu-2015-host", "arabic-2005"]
# The large graphs (run_large.sh) appear in the performance figure when their
# results exist; the ablation stays on the six graphs every stage was run on.
LARGE = ["uk-2005", "twitter-2010", "sk-2005", "com-friendster"]
SHORT = {"com-youtube": "YT", "cit-Patents": "CP", "soc-LiveJournal1": "LJ",
         "com-orkut": "OK", "eu-2015-host": "EU", "arabic-2005": "AB",
         "uk-2005": "UK", "twitter-2010": "TW", "sk-2005": "SK", "com-friendster": "FS"}
WALKERS = ["Node2vec", "Node2vec_weighted", "Metapath", "Metapath_weighted", "PPR_second"]

# Which measured configuration stands for "ours" in the performance figure.
OURS_GPU = {"Node2vec": "GPU opt", "Node2vec_weighted": "GPU als", "Metapath": "GPU idx",
            "Metapath_weighted": "GPU als", "PPR_second": "GPU opt"}
OURS_HYBRID = {"Node2vec": "fetch:both", "Node2vec_weighted": "fetch:both",
               "Metapath": "hybrid idx", "Metapath_weighted": "hybrid als",
               "PPR_second": "hybrid opt"}
OURS_NOTE = {
    "Node2vec": "lazy accept; hybrid adds the CPU hash table and fat edges",
    "Node2vec_weighted": "lazy accept + alias; hybrid adds the CPU hash table and fat edges",
    "Metapath": "label index",
    "Metapath_weighted": "label index + alias",
    "PPR_second": "lazy accept + per-step constants",
}

# Ablation: each stage adds one optimization to the one before it. The label
# index and the CPU hash table / fat edges are left out of it, so no stage may
# use them: Metapath_weighted's alias stages are the runs without the index (aln).
STAGES = [
    ("flexi", "FlexiWalker"),
    ("lazy", "Ours (+Lazy Accept, Constant)"),
    ("alias", "Ours (+Alias Proposal)"),
    ("hybrid", "Ours (+Hybrid Execution)"),
]
STAGE_SRC = {
    "Node2vec": {"lazy": "GPU opt", "hybrid": "hybrid opt"},
    "Node2vec_weighted": {"lazy": "GPU opt", "alias": "GPU als", "hybrid": "hybrid als"},
    "Metapath": {"lazy": "GPU opt", "hybrid": "hybrid opt"},
    "Metapath_weighted": {"lazy": "GPU opt", "alias": "GPU aln", "hybrid": "hybrid aln"},
    "PPR_second": {"lazy": "GPU opt", "hybrid": "hybrid opt"},
}


def load():
    r = {}  # (walker, config, dataset) -> Msteps/s
    with open(os.path.join(HERE, "results", "summary.csv")) as f:
        for x in csv.DictReader(f):
            r[(x["walker"], x["config"], x["dataset"])] = float(x["msteps_per_s"])
    pat = re.compile(r"^hybrid.*?steps=\d+\s+([\d.]+) Msteps/s", re.M)
    for path in glob.glob(os.path.join(HERE, "results", "fetch", "*.log")):
        d, w, n, _ = os.path.basename(path).rsplit(".", 3)
        v = [float(m.group(1)) for m in pat.finditer(open(path).read())]
        if v:
            r[(w, "fetch:" + n, d)] = statistics.mean(v)
    return r


def gmean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def nice_ticks(top, n=4):
    raw = top / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw)
    ticks = [0]
    while ticks[-1] < top:
        ticks.append(ticks[-1] + step)
    return ticks


def fmt(v):
    return f"{v:g}" if v < 10 or v != int(v) else f"{int(v)}"


def bar(x, y0, w, h, cls, tip):
    """A bar standing on the baseline y0, rounded at the data end only."""
    r = min(3, w / 2, h)
    y = y0 - h
    d = (f"M{x:.1f},{y0:.1f}V{y + r:.1f}Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f}"
         f"H{x + w - r:.1f}Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f}V{y0:.1f}Z")
    return f'<path class="{cls}" d="{d}"><title>{html.escape(tip)}</title></path>'


def svg_open(w, h, label):
    return (f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="{html.escape(label)}" xmlns="http://www.w3.org/2000/svg">')


def axis(ticks, x0, x1, y0, scale, unit=""):
    out = []
    for t in ticks:
        y = y0 - t * scale
        out.append(f'<line class="grid" x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<text class="tick" x="{x0 - 6}" y="{y + 3.5:.1f}" text-anchor="end">'
                   f'{fmt(t)}{unit}</text>')
    out.append(f'<line class="base" x1="{x0}" x2="{x1}" y1="{y0}" y2="{y0}"/>')
    return out


def perf_datasets(r):
    return DATASETS + [d for d in LARGE if any((w, "GPU", d) in r for w in WALKERS)]


def perf_value(r, walker, role, d):
    """Throughput of one bar, or None if that run is missing (did not fit or
    timed out). role: 0 FlexiWalker, 1 ours on the GPU, 2 ours on GPU + CPU.
    The large graphs have one "ours" configuration (see run_large.sh)."""
    if role == 0:
        return r.get((walker, "GPU", d))
    cfg = (OURS_GPU, OURS_HYBRID)[role - 1][walker]
    alt = ("GPU ours", "hybrid ours")[role - 1]
    return r.get((walker, cfg, d), r.get((walker, alt, d)))


def perf_panel(r, walker):
    datasets = perf_datasets(r)
    W, H, L, R, T, B = (380 if len(datasets) <= 6 else 560), 236, 44, 8, 12, 30
    series = [("s0", "FlexiWalker", 0), ("s1", "Ours, GPU", 1), ("s2", "Ours, GPU + CPU", 2)]
    vals = {(c, d): perf_value(r, walker, c, d) for _, _, c in series for d in datasets}
    ticks = nice_ticks(max(v for v in vals.values() if v))
    y0, scale = H - B, (H - B - T) / ticks[-1]
    out = [svg_open(W, H, f"{walker}: million steps per second by dataset")]
    out += axis(ticks, L, W - R, y0, scale)
    gw = (W - L - R) / len(datasets)
    bw, gap = 14, 2
    for k, d in enumerate(datasets):
        gx = L + k * gw + (gw - (3 * bw + 2 * gap)) / 2
        for j, (cls, name, cfg) in enumerate(series):
            v = vals[(cfg, d)]
            if not v:
                continue
            rel = f" ({v / vals[(0, d)]:.2f}x FlexiWalker)" if vals[(0, d)] else ""
            tip = f"{d}, {name}: {v:.0f} M steps/s{rel}"
            out.append(bar(gx + j * (bw + gap), y0, bw, v * scale, cls, tip))
        out.append(f'<text class="tick" x="{L + (k + .5) * gw:.1f}" y="{y0 + 15}" '
                   f'text-anchor="middle">{SHORT[d]}</text>')
    out.append("</svg>")
    return "\n".join(out)


def ablation_data(r):
    data = {}
    for w in WALKERS:
        base = [r[(w, "GPU", d)] for d in DATASETS]
        row = {"flexi": 1.0}
        for key, cfg in STAGE_SRC[w].items():
            row[key] = gmean([r[(w, cfg, d)] / b for d, b in zip(DATASETS, base)])
        # A stage that does not apply to the walker (alias for unweighted ones)
        # repeats the value of the stage before it, so every walker has all bars.
        prev = None
        for key, _ in STAGES:
            row[key] = row.get(key, prev)
            prev = row[key]
        data[w] = {key: row[key] for key, _ in STAGES}
    return data


def ablation_svg(data):
    W, H, L, R, T, B = 1000, 340, 44, 10, 18, 34
    top = max(v for row in data.values() for v in row.values())
    ticks = nice_ticks(top * 1.06)
    y0, scale = H - B, (H - B - T) / ticks[-1]
    out = [svg_open(W, H, "Geometric-mean speedup over FlexiWalker as optimizations are added")]
    out += axis(ticks, L, W - R, y0, scale, "x")
    gw = (W - L - R) / len(WALKERS)
    bw, gap = 27, 2
    for k, w in enumerate(WALKERS):
        present = [(i, key, name) for i, (key, name) in enumerate(STAGES) if key in data[w]]
        gx = L + k * gw + (gw - (len(present) * (bw + gap) - gap)) / 2
        for j, (i, key, name) in enumerate(present):
            v = data[w][key]
            x = gx + j * (bw + gap)
            out.append(bar(x, y0, bw, v * scale, f"s{i}", f"{w}, {name}: {v:.2f}x"))
            out.append(f'<text class="val" x="{x + bw / 2:.1f}" y="{y0 - v * scale - 5:.1f}" '
                       f'text-anchor="middle">{v:.2f}</text>')
        out.append(f'<text class="cat" x="{L + (k + .5) * gw:.1f}" y="{y0 + 20}" '
                   f'text-anchor="middle">{w}</text>')
    out.append("</svg>")
    return "\n".join(out)


LIGHT = {"surface": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e8eb",
         "base": "#9aa0a6", "s": ["#8b9199", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]}


def standalone(svg, extra_h=0):
    """A figure that carries its own (light) colours, for use outside the page."""
    css = (f".grid{{stroke:{LIGHT['grid']};stroke-width:1}}.base{{stroke:{LIGHT['base']};stroke-width:1}}"
           f"text{{font-family:Inter,Helvetica,Arial,sans-serif;fill:{LIGHT['muted']};font-size:11px}}"
           f".val{{fill:{LIGHT['text']};font-size:11px}}.cat,.ttl{{fill:{LIGHT['text']};font-size:12px;font-weight:600}}"
           + "".join(f".s{i}{{fill:{c}}}" for i, c in enumerate(LIGHT["s"])))
    return svg.replace(">", f"><style>{css}</style>", 1)


def legend(items):
    return ('<ul class="legend">' + "".join(
        f'<li><span class="sw s{i}"></span>{html.escape(name)}</li>' for i, name in items) + "</ul>")


def perf_table(r):
    rows = []
    num = lambda v: f"{v:.0f}" if v else "n/a"
    rel = lambda v, f: f"{v / f:.2f}x" if v and f else ""
    for w in WALKERS:
        for d in perf_datasets(r):
            f, g, h = (perf_value(r, w, k, d) for k in range(3))
            rows.append(f"<tr><td>{w}</td><td>{d}</td><td>{num(f)}</td><td>{num(g)}</td>"
                        f"<td>{rel(g, f)}</td><td>{num(h)}</td><td>{rel(h, f)}</td></tr>")
    return ("<table><thead><tr><th>Walker</th><th>Dataset</th><th>FlexiWalker</th>"
            "<th>Ours, GPU</th><th></th><th>Ours, GPU + CPU</th><th></th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def ablation_table(data):
    head = "".join(f"<th>{html.escape(n)}</th>" for _, n in STAGES)
    rows = "".join(
        f"<tr><td>{w}</td>" + "".join(
            f"<td>{data[w][k]:.2f}x</td>" if k in data[w] else '<td class="na">n/a</td>'
            for k, _ in STAGES) + "</tr>" for w in WALKERS)
    return f"<table><thead><tr><th>Walker</th>{head}</tr></thead><tbody>{rows}</tbody></table>"


PAGE = """<title>FlexiWalker Hybrid Results</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap">
<style>
/* Layout: a lab report. One column, figures full width, numbers behind each figure. */
:root {
  --surface: #f6f7f9; --panel: #ffffff; --text: #191919; --muted: #666666;
  --rule: #dfe2e6; --grid: #e6e8eb; --base: #9aa0a6;
  --s0: #8b9199; --s1: #257de0; --s2: #f47230; --s3: #00b894; --s4: #f2a600; --s5: #ee7fac;
  --display: "Space Grotesk", "Inter", system-ui, sans-serif;
  --body: "Inter", system-ui, -apple-system, "Segoe UI", sans-serif;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --surface: #111315; --panel: #191919; --text: #efefef; --muted: #9c9c9c;
    --rule: #2c3035; --grid: #2a2d31; --base: #5f656c;
    --s0: #8a9099; --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05; --s5: #e24d8b;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface: #111315; --panel: #191919; --text: #efefef; --muted: #9c9c9c;
  --rule: #2c3035; --grid: #2a2d31; --base: #5f656c;
  --s0: #8a9099; --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05; --s5: #e24d8b;
}
body { background: var(--surface); color: var(--text); font-family: var(--body); line-height: 1.5; }
main { max-width: 1080px; margin: 0 auto; padding-block: 28px 48px;
  padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: flex; flex-direction: column; gap: 28px; }
h1 { font-family: var(--display); font-size: 26px; font-weight: 600; margin: 0; text-wrap: balance; }
h2 { font-family: var(--display); font-size: 18px; font-weight: 600; margin: 0; text-wrap: balance; }
h3 { font-size: 13px; font-weight: 600; margin: 0; }
p { margin: 0; max-width: 68ch; }
.lede, .note, figcaption { color: var(--muted); font-size: 13px; }
section { display: flex; flex-direction: column; gap: 14px; }
figure { margin: 0; background: var(--panel); border: 1px solid var(--rule); border-radius: 8px;
  padding: 16px; display: flex; flex-direction: column; gap: 12px; }
.panels { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 440px), 1fr)); gap: 18px 20px; }
.panel { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
.panel small { color: var(--muted); font-size: 11.5px; }
.scroll { overflow-x: auto; }
svg { display: block; max-width: 100%; height: auto; }
.scroll svg { max-width: none; }
.grid { stroke: var(--grid); stroke-width: 1; }
.base { stroke: var(--base); stroke-width: 1; }
svg text { font-family: var(--body); font-size: 11px; fill: var(--muted); font-variant-numeric: tabular-nums; }
svg .val { fill: var(--text); }
svg .cat { fill: var(--text); font-size: 12px; font-weight: 600; }
.s0 { fill: var(--s0); } .s1 { fill: var(--s1); } .s2 { fill: var(--s2); }
.s3 { fill: var(--s3); } .s4 { fill: var(--s4); } .s5 { fill: var(--s5); }
svg path:hover { opacity: .78; }
.legend { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 12.5px; }
.legend li { display: flex; align-items: center; gap: 7px; }
.sw { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.sw.s0 { background: var(--s0); } .sw.s1 { background: var(--s1); } .sw.s2 { background: var(--s2); }
.sw.s3 { background: var(--s3); } .sw.s4 { background: var(--s4); } .sw.s5 { background: var(--s5); }
details { font-size: 12.5px; }
summary { cursor: pointer; color: var(--muted); }
summary:focus-visible { outline: 2px solid var(--s1); outline-offset: 2px; }
.tablewrap { overflow-x: auto; margin-top: 10px; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; white-space: nowrap; }
th, td { text-align: right; padding: 4px 10px; border-bottom: 1px solid var(--rule); }
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
th { font-weight: 600; color: var(--muted); }
.abl th:nth-child(2), .abl td:nth-child(2) { text-align: right; }
.na { color: var(--muted); }
</style>
<main>
  <header>
    <h1>FlexiWalker Hybrid Results</h1>
    <p class="lede">Kernel throughput on the GB10 (unified memory), walkers started in vertex-id order. FlexiWalker is the original GPU kernel; everything else is built on top of it.</p>
  </header>

  <section>
    <h2>Performance against FlexiWalker</h2>
    <figure>
      __LEGEND_PERF__
      <div class="panels">__PANELS__</div>
      <figcaption>Million walk steps per second, higher is better. Each panel has its own scale. Hover a bar for its value. YT com-youtube, CP cit-Patents, LJ soc-LiveJournal1, OK com-orkut, EU eu-2015-host, AB arabic-2005, UK uk-2005, TW twitter-2010, SK sk-2005, FS com-friendster. On the four large graphs "ours" leaves out what does not fit in 121 GB next to the graph: the CPU hash table and fat edges everywhere, alias tables everywhere but UK.</figcaption>
      <details><summary>Show the numbers</summary><div class="tablewrap">__TABLE_PERF__</div></details>
    </figure>
  </section>

  <section>
    <h2>Ablation on top of FlexiWalker</h2>
    <figure>
      __LEGEND_ABL__
      <div class="scroll">__ABLATION__</div>
      <figcaption>Geometric-mean speedup over FlexiWalker across the six datasets. Each bar adds one optimization to the bar on its left; where one does not apply to a walker (alias proposal for Node2vec, Metapath and PPR_second), its bar repeats the one before it.</figcaption>
      <details><summary>Show the numbers</summary><div class="tablewrap abl">__TABLE_ABL__</div></details>
    </figure>
    <p class="note">The label index and the CPU hash table / fat edges are not part of this ablation, and no bar uses them. Metapath_weighted's alias stages were measured in a later run than the others; rerunning the lazy-accept configuration alongside them moved it by 5% or less (9% on com-youtube).</p>
  </section>
</main>
"""


def main():
    r = load()
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    panels, perf_svgs = [], []
    for w in WALKERS:
        svg = perf_panel(r, w)
        perf_svgs.append((w, svg))
        panels.append(f'<div class="panel"><h3>{w}</h3><small>Ours: {OURS_NOTE[w]}</small>{svg}</div>')
    data = ablation_data(r)
    abl = ablation_svg(data)
    page = (PAGE
            .replace("__LEGEND_PERF__", legend([(0, "FlexiWalker (GPU)"), (1, "Ours, GPU"),
                                                (2, "Ours, GPU + CPU")]))
            .replace("__PANELS__", "\n".join(panels))
            .replace("__TABLE_PERF__", perf_table(r))
            .replace("__LEGEND_ABL__", legend(list(enumerate(n for _, n in STAGES))))
            .replace("__ABLATION__", abl)
            .replace("__TABLE_ABL__", ablation_table(data)))
    with open(os.path.join(HERE, "figures", "results.html"), "w") as f:
        f.write(page)

    # Standalone figures (light colours baked in): the panels stacked in a grid.
    cols, pw, ph = (3, 380, 262) if len(perf_datasets(r)) <= 6 else (2, 560, 262)
    rows = math.ceil(len(perf_svgs) / cols)
    grid = [svg_open(cols * pw, rows * ph, "Throughput against FlexiWalker")]
    for k, (w, svg) in enumerate(perf_svgs):
        x, y = (k % cols) * pw, (k // cols) * ph
        inner = svg[svg.index(">") + 1:svg.rindex("</svg>")]
        grid.append(f'<g transform="translate({x},{y})"><text class="ttl" x="44" y="14">{w}</text>'
                    f'<g transform="translate(0,22)">{inner}</g></g>')
    lx, ly = (len(perf_svgs) % cols) * pw + 60, (rows - 1) * ph + 60
    for j, name in enumerate(["FlexiWalker (GPU)", "Ours, GPU", "Ours, GPU + CPU"]):
        grid.append(f'<rect class="s{j}" x="{lx}" y="{ly + j * 22}" width="12" height="12" rx="3"/>'
                    f'<text class="val" x="{lx + 20}" y="{ly + j * 22 + 10}">{name}</text>')
    grid.append("</svg>")
    with open(os.path.join(HERE, "figures", "perf.svg"), "w") as f:
        f.write(standalone("\n".join(grid)))
    with open(os.path.join(HERE, "figures", "ablation.svg"), "w") as f:
        f.write(standalone(abl))
    for w in WALKERS:
        print(w, " ".join(f"{k}={v:.2f}" for k, v in data[w].items()))


if __name__ == "__main__":
    main()
