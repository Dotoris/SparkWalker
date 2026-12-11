#!/usr/bin/env python3
"""Plots the sampler comparison (run_samplers.sh, results/samplers/).

  python3 plot_samplers.py [walker ...]     (default: every walker with results)

writes

  figures/samplers.svg    one row per walker: GPU-only and CPU-only panels
  figures/samplers_log.png  the same figure through Pillow (samplers.png is
                            the paper-style figure from plot_samplers_norm.py)
  figures/samplers.html   page with the same panels (light and dark), hover
                          values and every number as a table

Throughput is on a log scale, shared by every panel, because the methods span
four orders of magnitude. The label above each RJS bar is RJS's throughput
divided by the fastest of the other three methods on the same device (below
1x means RJS is not the fastest there).
"""
import html
import math
import os
import sys

import plot_png as G
import plot_results as P
import summarize_samplers as S

WALKERS = [
    ("Node2vec", "p = 2, q = 0.5, 80 steps"),
    ("Node2vec_weighted", "Node2vec bias times the edge weight, 80 steps"),
    ("Metapath", "only edges whose label follows the schema 0-1-2-3-4, 5 steps"),
    ("Metapath_weighted", "Metapath weighted by the edge weight, 5 steps"),
    ("PPR_second", "second-order PageRank, alpha = 0.2, 80 steps"),
]
METHODS = [("its", "ITS", "inverse transform"), ("als", "ALS", "alias table"),
           ("rjs", "RJS", "rejection"), ("rvs", "RVS", "reservoir")]
SLOT = {"its": 1, "als": 2, "rjs": 3, "rvs": 4}  # fixed categorical order (P.LIGHT["s"])
DEVICES = [("gpu", "GPU only", ""), ("cpu", "CPU only", "20 threads")]
CAPPED = {"eu-2015-host", "arabic-2005"}  # run_samplers.sh default: ~1M walks, not one per vertex

PW, PH = 500, 300  # one panel
L, R, T, B = 46, 12, 34, 30
ROWHEAD = 30       # walker name above each row of the standalone figure


def tick_label(t):
    return f"{t:g}" if t < 1000 else f"{t:,.0f}"


def rjs_ratio(best, ds, dev):
    rjs = best.get((ds, f"{dev}-rjs"))
    others = [best[(ds, f"{dev}-{m}")] for m, _, _ in METHODS if m != "rjs" and (ds, f"{dev}-{m}") in best]
    return rjs / max(others) if rjs and others else None


def ratio_label(x):
    return f"{x:.0f}×" if x >= 10 else f"{x:.1f}×" if x >= 1 else f"{x:.3g}×"


def panel(best, datasets, dev, title, sub, lo, hi):
    """Primitives of one panel in local coordinates:
    ("line", x1, y1, x2, y2, cls) / ("bar", x, y0, w, h, slot, tip) /
    ("text", x, y, s, cls, anchor) with y on the text baseline."""
    out = []
    y0 = PH - B
    scale = (y0 - T) / (hi - lo)
    ypos = lambda v: y0 - (math.log10(v) - lo) * scale
    out.append(("text", L, 14, title, "ttl", "start"))
    if sub:
        out.append(("text", L + 8 + 7.2 * len(title), 14, sub, "tick", "start"))
    for e in range(lo, math.floor(hi) + 1):
        t = 10.0 ** e
        y = ypos(t)
        if e != lo:
            out.append(("line", L, y, PW - R, y, "grid"))
        out.append(("text", L - 6, y + 3.5, tick_label(t), "tick", "end"))
    out.append(("line", L, y0, PW - R, y0, "base"))
    gw = (PW - L - R) / len(datasets)
    bw, gap = 13, 2
    for k, ds in enumerate(datasets):
        gx = L + k * gw + (gw - (4 * bw + 3 * gap)) / 2
        rjs = best.get((ds, f"{dev}-rjs"))
        for j, (m, name, _) in enumerate(METHODS):
            v = best.get((ds, f"{dev}-{m}"))
            if not v:
                continue
            x = gx + j * (bw + gap)
            if m == "rjs":
                r = rjs_ratio(best, ds, dev)
                rel = f", {r:.2f}× the fastest other method" if r else ""
                if r:  # above RJS, or above a taller neighbour the label would otherwise overlap
                    near = [best.get((ds, f"{dev}-{n}"), 0) for n in ("als", "rvs")]
                    out.append(("text", x + bw / 2, ypos(max([v] + near)) - 5, ratio_label(r), "val", "middle"))
            else:
                rel = f", {v / rjs:.3g}× RJS" if rjs else ""
            tip = f"{ds}, {dev.upper()} {name}: {v:,.1f} M steps/s{rel}"
            out.append(("bar", x, y0, bw, y0 - ypos(v), SLOT[m], tip))
        lab = P.SHORT.get(ds, ds) + ("*" if ds in CAPPED else "")
        out.append(("text", L + (k + .5) * gw, y0 + 17, lab, "tick", "middle"))
    out.append(("text", 12, T + (y0 - T) / 2, "M steps/s (log)", "tick", "vlabel"))
    return out


def legend_prims():
    out, x = [], L
    for m, name, long in METHODS:
        label = f"{name} ({long})"
        out.append(("swatch", x, 2, SLOT[m]))
        out.append(("text", x + 18, 12, label, "leg", "start"))
        x += 30 + 6.6 * len(label)
    return out


def translate(prims, dx, dy):
    moved = []
    for p in prims:
        if p[0] == "line":
            moved.append(("line", p[1] + dx, p[2] + dy, p[3] + dx, p[4] + dy, p[5]))
        else:
            moved.append((p[0], p[1] + dx, p[2] + dy) + p[3:])
    return moved


# ---- SVG ------------------------------------------------------------------

def to_svg(prims, w, h, label):
    out = [P.svg_open(w, h, label)]
    for p in prims:
        if p[0] == "line":
            out.append(f'<line class="{p[5]}" x1="{p[1]:.1f}" x2="{p[3]:.1f}" y1="{p[2]:.1f}" y2="{p[4]:.1f}"/>')
        elif p[0] == "bar":
            _, x, y0, bw, bh, slot, tip = p
            path = P.bar(x, y0, bw, bh, f"s{slot}", tip)
            # data-tip drives the page's tooltip; <title> stays for the standalone file.
            out.append(path.replace("<path ", f'<path data-tip="{html.escape(tip)}" ', 1))
        elif p[0] == "swatch":
            out.append(f'<rect class="s{p[3]}" x="{p[1]:.1f}" y="{p[2]:.1f}" width="12" height="12" rx="3"/>')
        elif p[0] == "text":
            _, x, y, s, cls, anchor = p
            if anchor == "vlabel":
                out.append(f'<text class="{cls}" transform="translate({x:.1f},{y:.1f}) rotate(-90)" '
                           f'text-anchor="middle">{html.escape(s)}</text>')
            else:
                out.append(f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">'
                           f'{html.escape(s)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def standalone(svg):
    c = P.LIGHT
    css = (f".grid{{stroke:{c['grid']};stroke-width:1}}.base{{stroke:{c['base']};stroke-width:1}}"
           f"text{{font-family:Inter,Helvetica,Arial,sans-serif;fill:{c['muted']};font-size:11px}}"
           f".val{{fill:{c['text']};font-size:10.5px}}.leg{{fill:{c['text']};font-size:12px}}"
           f".ttl{{fill:{c['text']};font-size:13px;font-weight:600}}"
           f".row{{fill:{c['text']};font-size:15px;font-weight:600}}"
           + "".join(f".s{i}{{fill:{col}}}" for i, col in enumerate(c["s"])))
    svg = svg.replace("<svg ", f'<svg style="background:{c["surface"]}" ', 1)
    return svg.replace(">", f"><style>{css}</style>", 1)


# ---- PNG ------------------------------------------------------------------

def to_png(prims, w, h, name):
    C = G.C
    cv = G.Canvas(w, h)
    style = {"tick": (11, C["muted"], False), "val": (10.5, C["text"], False),
             "leg": (12, C["text"], False), "ttl": (13, C["text"], True), "row": (15, C["text"], True)}
    for p in prims:
        if p[0] == "line":
            cv.line(p[1], p[2], p[3], p[4], C[p[5]])
        elif p[0] == "bar":
            cv.bar(p[1], p[2], p[3], p[4], C["s"][p[5]])
        elif p[0] == "swatch":
            cv.swatch(p[1], p[2], C["s"][p[3]])
        elif p[0] == "text":
            _, x, y, s, cls, anchor = p
            size, color, bold = style[cls]
            if anchor == "vlabel":  # rotated axis title
                f = G.font(size, bold)
                im = G.Image.new("RGBA", (int(f.getlength(s)) + 4, int(size * G.S * 1.4)), (0, 0, 0, 0))
                G.ImageDraw.Draw(im).text((0, 0), s, font=f, fill=color)
                im = im.rotate(90, expand=True)
                cv.im.paste(im, (int(x * G.S - im.width / 2), int(y * G.S - im.height / 2)), im)
            else:
                cv.text(x, y, s, size=size, color=color, bold=bold,
                        anchor={"start": "ls", "middle": "ms", "end": "rs"}[anchor])
    cv.save(name)


# ---- page -----------------------------------------------------------------

def table(data):
    cols = [(f"{d}-{m}", n) for d, _, _ in DEVICES for m, n, _ in METHODS]
    refs = [("gpu-flexi", "FlexiWalker default (GPU)"), ("cpu-rjs-ilv", "RJS, interleaved (CPU)")]
    head = ("<tr><th rowspan=2>Walker</th><th rowspan=2>Dataset</th><th rowspan=2>Walks</th>"
            "<th colspan=4>GPU only</th><th colspan=4>CPU only</th><th colspan=2>Reference kernels</th></tr><tr>"
            + "".join(f"<th>{n}</th>" for _, n in cols)
            + "".join(f"<th>{html.escape(n)}</th>" for _, n in refs) + "</tr>")
    rows = []
    for w, (best, walkers, datasets) in data.items():
        for i, ds in enumerate(datasets):
            top = {d: max(best.get((ds, f"{d}-{m}"), 0) for m, _, _ in METHODS) for d, _, _ in DEVICES}
            cells = []
            for key, _ in cols:
                v = best.get((ds, key))
                win = ' class="win"' if v and v == top[key[:3]] else ""
                cells.append(f"<td{win}>{v:,.1f}</td>" if v else '<td class="na">n/a</td>')
            for key, _ in refs:
                v = best.get((ds, key))
                cells.append(f"<td>{v:,.1f}</td>" if v else '<td class="na">not run</td>')
            first = f'<td rowspan="{len(datasets)}" class="wk">{w}</td>' if i == 0 else ""
            rows.append(f"<tr{' class=grp' if i == 0 else ''}>{first}<td>{ds}{'*' if ds in CAPPED else ''}</td>"
                        f"<td>{walkers.get(ds, 0):,}</td>" + "".join(cells) + "</tr>")
    return f"<table><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>"


PAGE = """<title>FlexiWalker Sampler Comparison</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600&display=swap">
<style>
/* Layout: a lab report. One figure per walker, GPU and CPU panels side by side, numbers at the end. */
:root {
  --surface: #f6f7f9; --panel: #ffffff; --text: #191919; --muted: #666666;
  --rule: #dfe2e6; --grid: #e6e8eb; --base: #9aa0a6; --tipbg: #191919; --tipfg: #ffffff;
  --s1: #257de0; --s2: #f47230; --s3: #00b894; --s4: #f2a600;
  --display: "Space Grotesk", "Inter", system-ui, sans-serif;
  --body: "Inter", system-ui, -apple-system, "Segoe UI", sans-serif;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --surface: #111315; --panel: #191919; --text: #efefef; --muted: #9c9c9c;
    --rule: #2c3035; --grid: #2a2d31; --base: #5f656c; --tipbg: #efefef; --tipfg: #191919;
    --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface: #111315; --panel: #191919; --text: #efefef; --muted: #9c9c9c;
  --rule: #2c3035; --grid: #2a2d31; --base: #5f656c; --tipbg: #efefef; --tipfg: #191919;
  --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05;
}
body { background: var(--surface); color: var(--text); font-family: var(--body); line-height: 1.5; }
main { max-width: 1080px; margin: 0 auto; padding-block: 28px 48px;
  padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: flex; flex-direction: column; gap: 22px; }
h1 { font-family: var(--display); font-size: 26px; font-weight: 600; margin: 0; text-wrap: balance; }
h2 { font-family: var(--display); font-size: 18px; font-weight: 600; margin: 0; }
h2 small { font-family: var(--body); font-size: 12.5px; font-weight: 400; color: var(--muted); margin-left: 10px; }
p { margin: 0; max-width: 72ch; }
header { display: flex; flex-direction: column; gap: 10px; }
.lede, .how { color: var(--muted); font-size: 13px; }
.lede strong { color: var(--text); font-weight: 600; }
figure { margin: 0; background: var(--panel); border: 1px solid var(--rule); border-radius: 8px;
  padding: 16px; display: flex; flex-direction: column; gap: 12px; }
.panels { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr)); gap: 12px 20px; }
.panels > div { min-width: 0; }
svg { display: block; max-width: 100%; height: auto; }
.grid { stroke: var(--grid); stroke-width: 1; }
.base { stroke: var(--base); stroke-width: 1; }
svg text { font-family: var(--body); font-size: 11px; fill: var(--muted); font-variant-numeric: tabular-nums; }
svg .val { fill: var(--text); font-size: 10.5px; font-weight: 500; }
svg .ttl { fill: var(--text); font-size: 13px; font-weight: 600; }
.s1 { fill: var(--s1); } .s2 { fill: var(--s2); } .s3 { fill: var(--s3); } .s4 { fill: var(--s4); }
svg path[data-tip]:hover { opacity: .78; }
.legend { list-style: none; margin: 0; padding: 0; display: flex; flex-wrap: wrap; gap: 6px 20px; font-size: 12.5px; }
.legend li { display: flex; align-items: center; gap: 7px; }
.legend span.dim { color: var(--muted); }
.sw { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.sw.s1 { background: var(--s1); } .sw.s2 { background: var(--s2); }
.sw.s3 { background: var(--s3); } .sw.s4 { background: var(--s4); }
#tip { position: fixed; pointer-events: none; z-index: 20; background: var(--tipbg); color: var(--tipfg);
  font-size: 12px; padding: 5px 8px; border-radius: 5px; max-width: 320px; font-variant-numeric: tabular-nums; }
section { display: flex; flex-direction: column; gap: 10px; }
details { font-size: 12.5px; }
summary { cursor: pointer; color: var(--muted); }
summary:focus-visible { outline: 2px solid var(--s1); outline-offset: 2px; }
.tablewrap { overflow-x: auto; margin-top: 10px; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; white-space: nowrap; }
th, td { text-align: right; padding: 4px 10px; border-bottom: 1px solid var(--rule); }
th:first-child, td:first-child, td.wk, th:nth-child(2), tbody td:nth-child(2) { text-align: left; }
tbody tr:not(.grp) td:first-child { text-align: left; }
td.wk { vertical-align: top; font-weight: 600; }
tr.grp td { border-top: 1px solid var(--base); }
thead tr:first-child th { text-align: center; }
th { font-weight: 600; color: var(--muted); }
td.win { font-weight: 600; }
.na { color: var(--muted); }
</style>
<main>
  <header>
    <h1>FlexiWalker Sampler Comparison</h1>
    <p class="lede">__LEDE__</p>
    __LEGEND__
    <p class="how">__HOW__</p>
  </header>
  __SECTIONS__
  <section>
    <h2>All numbers</h2>
    <details><summary>Show the table (best of the timed reps, M steps/s; bold is the fastest of the four on that device)</summary>
      <div class="tablewrap">__TABLE__</div></details>
  </section>
</main>
<div id="tip" hidden></div>
<script>
const tip = document.getElementById("tip");
function place(e) {
  const r = tip.getBoundingClientRect();
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + r.width > innerWidth - 8) x = e.clientX - r.width - 14;
  if (y + r.height > innerHeight - 8) y = e.clientY - r.height - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
document.querySelectorAll("[data-tip]").forEach(el => {
  el.addEventListener("pointerenter", e => { tip.textContent = el.dataset.tip; tip.hidden = false; place(e); });
  el.addEventListener("pointermove", place);
  el.addEventListener("pointerleave", () => { tip.hidden = true; });
});
</script>
"""


def main():
    want = sys.argv[1:] or [w for w, _ in WALKERS]
    notes = dict(WALKERS)
    data = {}
    for w in want:
        best, _, walkers, _, datasets = S.load(os.path.join(P.HERE, "results", "samplers"), w)
        if best:
            data[w] = (best, walkers, datasets)
    if not data:
        sys.exit("no results in results/samplers")
    os.makedirs(os.path.join(P.HERE, "figures"), exist_ok=True)

    # One log scale for every panel: whole decades, headroom for the labels.
    vals = [v for best, _, _ in data.values() for (ds, m), v in best.items()
            if m[:3] in ("gpu", "cpu") and m[4:] in SLOT]
    lo, hi = math.floor(math.log10(min(vals))), math.log10(max(vals) * 2.4)

    rows = {w: [panel(best, datasets, d, t, s, lo, hi) for d, t, s in DEVICES]
            for w, (best, _, datasets) in data.items()}

    # Standalone figure: legend on top, then per walker its name and two panels.
    prims, y = legend_prims(), 28
    for w, pans in rows.items():
        prims.append(("text", L, y + 18, w, "row", "start"))
        prims.append(("text", L + 12 + 8.6 * len(w), y + 18, notes.get(w, ""), "tick", "start"))
        for k, pr in enumerate(pans):
            prims += translate(pr, k * PW, y + ROWHEAD)
        y += ROWHEAD + PH + 8
    w_px, h_px = 2 * PW, y
    svg = to_svg(prims, w_px, h_px, "Throughput of ITS, ALS, RJS and RVS per walker, GPU only and CPU only")
    with open(os.path.join(P.HERE, "figures", "samplers.svg"), "w") as f:
        f.write(standalone(svg))
    to_png(prims, w_px, h_px, "samplers_log.png")

    # Page.
    combos = [(w, ds, d, rjs_ratio(best, ds, d)) for w, (best, _, dss) in data.items()
              for ds in dss for d, _, _ in DEVICES]
    combos = [c for c in combos if c[3]]
    wins = [c for c in combos if c[3] >= 1]
    losses = [c for c in combos if c[3] < 1]
    span = lambda dev: [c[3] for c in wins if c[2] == dev]
    walkers_txt = ", ".join(data) if len(data) > 1 else next(iter(data))
    lede = (f"Each sampling method run on the GPU alone and on the CPU alone, on the six small graphs, "
            f"for {walkers_txt}. <strong>Rejection sampling (RJS) is the fastest method in "
            f"{len(wins)} of {len(combos)} walker, graph and device combinations</strong>")
    if span("gpu") and span("cpu"):
        lede += (f"; where it wins, it is {min(span('gpu')):.1f}–{max(span('gpu')):.0f}× the "
                 f"next-fastest method on the GPU and {min(span('cpu')):.1f}–{max(span('cpu')):.0f}"
                 f"× on the CPU.")
    else:
        lede += "."
    if losses:
        lede += " It is not the fastest for " + "; ".join(
            f"{w} on {ds} ({d.upper()}, {r:.3g}×)" for w, ds, d, r in losses) + "."
    legend = ('<ul class="legend">' + "".join(
        f'<li><span class="sw s{SLOT[m]}"></span>{n} <span class="dim">{html.escape(long)}</span></li>'
        for m, n, long in METHODS) + "</ul>")
    all_ds = sorted({ds for _, _, dss in data.values() for ds in dss},
                    key=lambda d: S.ORDER.index(d) if d in S.ORDER else 99)
    names = ", ".join(f"{P.SHORT[d]} {d}" for d in all_ds if d in P.SHORT)
    how = ("Million walk steps per second on a log scale, higher is better; every panel uses the same scale. "
           "The label above each RJS bar is its throughput divided by that of the fastest other method on "
           "the same device. Walks start in vertex-id order. Hover a bar for its value. "
           f"{names}. * About 1M walks spread over the vertex range instead of one walk per vertex, so the "
           "slow methods finish.")
    sections = []
    for w, pans in rows.items():
        svgs = "\n".join(f"<div>{to_svg(pr, PW, PH, f'{w}, {t}: M steps per second by dataset, log scale')}</div>"
                         for pr, (_, t, _) in zip(pans, DEVICES))
        sections.append(f'<section><h2>{w}<small>{html.escape(notes.get(w, ""))}</small></h2>'
                        f'<figure><div class="panels">{svgs}</div></figure></section>')
    page = (PAGE.replace("__LEDE__", lede).replace("__LEGEND__", legend).replace("__HOW__", html.escape(how))
            .replace("__SECTIONS__", "\n".join(sections)).replace("__TABLE__", table(data)))
    path = os.path.join(P.HERE, "figures", "samplers.html")
    with open(path, "w") as f:
        f.write(page)
    print("wrote", path)
    for w, ds, d, r in combos:
        print(f"  {w:18s} {ds:18s} {d}: RJS / next = {r:.2f}")


if __name__ == "__main__":
    main()
