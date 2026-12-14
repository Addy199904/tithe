"""A page that shows how a mixture-of-experts model uses its experts, for the profile it was measured on. Made by `preview`.

Top: one row per layer, one cell per expert, sorted by REAP score (how much an expert adds to the words that choose it, times its router weight).
The shade is the share of words that chose the expert. Marks show where cutting 25% and 50% would start.
Below: in every layer, the share of all expert work (REAP x words) that cutting 25% or 50% removes.
"""
import html
import json

CUTS = (.25, .5)


def facts(S):
    """Per layer with experts: words, experts sorted by REAP (number, share of words, REAP), and the share of the work each cut removes."""
    out = []
    for l, x in enumerate(S.get("moe") or []):
        if x is None:
            continue
        c, r = [float(v) for v in x["count"]], [float(v) for v in x["reap"]]
        E, w, k = len(c), max(1, int(x["words"])), int(x["per_word"])
        order = sorted(range(E), key=lambda i: -r[i])
        work = [r[i] * c[i] for i in range(E)]
        total = sum(work) or 1.0
        lost = {}
        for s in CUTS:
            n = max(k, E - round(s * E))                     # as steps.kept
            lost[s] = sum(work[i] for i in order[n:]) / total
        out.append(dict(layer=l + 1, words=w, per_word=k, experts=[dict(n=i, share=c[i] / w, reap=r[i]) for i in order], lost=lost,
                        keep={s: max(k, E - round(s * E)) for s in CUTS}))
    return out


def page(S, path, name):
    F = facts(S)
    if not F:
        return None
    data = json.dumps([dict(layer=f["layer"], words=f["words"], experts=[[e["n"], round(e["share"], 5), round(e["reap"], 5)] for e in f["experts"]],
                            lost=[round(f["lost"][s], 5) for s in CUTS], keep=[f["keep"][s] for s in CUTS]) for f in F])
    rows = "".join(f"<tr><td>{f['layer']}</td><td>{f['words']:,}</td><td>{100 * f['experts'][0]['share']:.1f}%</td><td>{100 * min(e['share'] for e in f['experts']):.2f}%</td>"
                   f"<td>{100 * f['lost'][.25]:.1f}%</td><td>{100 * f['lost'][.5]:.1f}%</td></tr>" for f in F)
    E, k = len(F[0]["experts"]), F[0]["per_word"]
    open(path, "w", encoding="utf-8").write(PAGE.replace("{NAME}", html.escape(name)).replace("{DATA}", data).replace("{ROWS}", rows)
                                            .replace("{E}", str(E)).replace("{K}", str(k)).replace("{L}", str(len(F))))
    return path


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{NAME}: how the experts are used</title>
<style>
.viz-root { color-scheme: light; --surface-1: #ffffff; --text-primary: #191919; --text-secondary: #666666; --grid: #e6e6e6; --empty: #f3f3f3;
  --series-1: #257de0; --series-2: #f47230; --mark: #191919;
  --s0: #cce3fd; --s1: #9dc8f7; --s2: #6aabf1; --s3: #338ced; --s4: #2370cd; --s5: #1757ac; --s6: #0e3d7e; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .viz-root { color-scheme: dark; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c;
  --grid: #333333; --empty: #262626; --series-1: #338ced; --series-2: #e76624; --mark: #efefef;
  --s0: #0e3d7e; --s1: #1757ac; --s2: #2370cd; --s3: #338ced; --s4: #6aabf1; --s5: #9dc8f7; --s6: #cce3fd; } }
:root[data-theme="dark"] .viz-root { color-scheme: dark; --surface-1: #191919; --text-primary: #efefef; --text-secondary: #9c9c9c; --grid: #333333; --empty: #262626;
  --series-1: #338ced; --series-2: #e76624; --mark: #efefef; --s0: #0e3d7e; --s1: #1757ac; --s2: #2370cd; --s3: #338ced; --s4: #6aabf1; --s5: #9dc8f7; --s6: #cce3fd; }
body { margin: 0; }
.viz-root { background: var(--surface-1); color: var(--text-primary); font: 14px/1.45 system-ui, "Segoe UI", sans-serif; padding: 24px; min-height: 100vh; box-sizing: border-box; }
h1 { font-size: 20px; margin: 0 0 4px; } h2 { font-size: 16px; margin: 28px 0 4px; }
p { margin: 0 0 8px; max-width: 900px; color: var(--text-secondary); }
svg text { fill: var(--text-secondary); font-size: 11px; } svg .ink { fill: var(--text-primary); }
.tip { position: fixed; pointer-events: none; background: var(--surface-1); color: var(--text-primary); border: 1px solid var(--grid); border-radius: 6px;
  padding: 6px 9px; font-size: 12px; box-shadow: 0 2px 8px rgba(0,0,0,.15); display: none; }
table { border-collapse: collapse; margin-top: 8px; } td, th { padding: 3px 10px; text-align: right; border-bottom: 1px solid var(--grid); }
th { color: var(--text-secondary); font-weight: 600; }
details { margin-top: 24px; } summary { cursor: pointer; color: var(--text-secondary); }
</style></head>
<body><div class="viz-root">
<h1>{NAME}: how the experts are used</h1>
<p>Measured on the words of the profile. Every word goes to {K} of the {E} experts of a layer. Each row is a layer; its experts are sorted by their REAP score
(how much they add to the words that choose them), the most useful on the left. The darker a cell, the more words chose that expert.
Cutting removes the experts on the right of a mark, the same share in every layer.</p>
<svg id="heat" role="img" aria-label="Share of words per expert, per layer"></svg>
<h2>What cutting removes</h2>
<p>In every layer: the share of all expert work (REAP score times words) that lies in the removed experts. Low values mean the cut experts did little for this profile.</p>
<svg id="lost" role="img" aria-label="Share of expert work removed per layer, for 25% and 50% cut"></svg>
<details><summary>Table</summary>
<table><tr><th>Layer</th><th>Words measured</th><th>Most chosen expert</th><th>Least chosen</th><th>Work removed, 25% cut</th><th>Work removed, 50% cut</th></tr>{ROWS}</table></details>
<div class="tip" id="tip"></div>
</div>
<script>
const D = {DATA}, E = {E}, NL = {L}, tip = document.getElementById("tip"), NS = "http://www.w3.org/2000/svg";
const el = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) { if (k === "fill" || k === "stroke") e.style[k] = a[k]; else e.setAttribute(k, a[k]); } if (p) p.appendChild(e); return e; };   // colours as styles: attributes take no var()
const show = (ev, h) => { tip.innerHTML = h; tip.style.display = "block"; tip.style.left = Math.min(ev.clientX + 14, innerWidth - 260) + "px"; tip.style.top = ev.clientY + 14 + "px"; };
const hide = () => tip.style.display = "none";
const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";
// heat map
const cs = Math.max(8, Math.min(14, Math.floor(860 / E))), gap = 2, left = 64, tp = 34, W = left + E * cs + 20, H = tp + NL * cs + 54;
const hs = document.getElementById("heat"); hs.setAttribute("viewBox", `0 0 ${W} ${H}`); hs.setAttribute("width", W); hs.setAttribute("height", H);
const most = Math.max(...D.flatMap(r => r.experts.map(e => e[1])));
const shade = v => `var(--s${Math.min(6, Math.floor(7 * Math.sqrt(v / most)))})`;
D.forEach((r, i) => {
  el("text", { x: left - 8, y: tp + i * cs + cs - 3, "text-anchor": "end" }, hs).textContent = "layer " + r.layer;
  r.experts.forEach((e, j) => {
    const c = el("rect", { x: left + j * cs, y: tp + i * cs, width: cs - gap, height: cs - gap, rx: 2, fill: shade(e[1]) }, hs);
    c.addEventListener("mousemove", ev => show(ev, `Layer ${r.layer}, expert ${e[0]}<br>chosen by ${pct(e[1])} of the words<br>REAP rank ${j + 1} of ${E}` +
      (j >= r.keep[1] ? "<br>removed at 50%" : "") + (j >= r.keep[0] ? " and 25%" : "")));
    c.addEventListener("mouseleave", hide);
  });
});
D[0].keep.forEach((k, s) => {
  const x = left + k * cs - gap / 2;
  el("line", { x1: x, x2: x, y1: tp - 6, y2: tp + NL * cs, stroke: "var(--mark)", "stroke-width": 2 }, hs);
  el("text", { x: x + 4, y: tp - 10, class: "ink" }, hs).textContent = (s ? "50%" : "25%") + " cut →";
});
el("text", { x: left, y: tp + NL * cs + 18 }, hs).textContent = "most useful (REAP)";
el("text", { x: left + E * cs - gap, y: tp + NL * cs + 18, "text-anchor": "end" }, hs).textContent = "least useful";
const lg = left, ly = tp + NL * cs + 32;
for (let s = 0; s < 7; s++) el("rect", { x: lg + 150 + s * 22, y: ly, width: 20, height: 10, rx: 2, fill: `var(--s${s})` }, hs);
el("text", { x: lg + 144, y: ly + 9, "text-anchor": "end" }, hs).textContent = "share of words: 0";
el("text", { x: lg + 150 + 7 * 22 + 4, y: ly + 9 }, hs).textContent = pct(most);
// lines
const lw = Math.max(560, Math.min(900, 40 * NL + 160)), lh = 260, pl = 48, pr = 110, pt = 16, pb = 34;
const ls = document.getElementById("lost"); ls.setAttribute("viewBox", `0 0 ${lw} ${lh}`); ls.setAttribute("width", lw); ls.setAttribute("height", lh);
const ym = Math.max(.05, Math.ceil(Math.max(...D.map(r => r.lost[1])) * 10) / 10), X = i => pl + (NL > 1 ? i * (lw - pl - pr) / (NL - 1) : 0), Y = v => pt + (1 - v / ym) * (lh - pt - pb);
for (let g = 0; g <= 4; g++) { const v = ym * g / 4; el("line", { x1: pl, x2: lw - pr, y1: Y(v), y2: Y(v), stroke: "var(--grid)", "stroke-width": 1 }, ls);
  el("text", { x: pl - 6, y: Y(v) + 4, "text-anchor": "end" }, ls).textContent = pct(v, 0); }
D.forEach((r, i) => { if (NL <= 24 || i % 2 === 0) el("text", { x: X(i), y: lh - pb + 16, "text-anchor": "middle" }, ls).textContent = r.layer; });
el("text", { x: (pl + lw - pr) / 2, y: lh - 4, "text-anchor": "middle" }, ls).textContent = "layer";
[0, 1].forEach(s => {
  const col = `var(--series-${s + 1})`, pts = D.map((r, i) => [X(i), Y(r.lost[s])]);
  el("polyline", { points: pts.map(p => p.join(",")).join(" "), fill: "none", stroke: col, "stroke-width": 2 }, ls);
  pts.forEach((p, i) => { el("circle", { cx: p[0], cy: p[1], r: 4, fill: col, stroke: "var(--surface-1)", "stroke-width": 2 }, ls);
    const hit = el("circle", { cx: p[0], cy: p[1], r: 10, fill: "transparent" }, ls);
    hit.addEventListener("mousemove", ev => show(ev, `Layer ${D[i].layer}<br>${s ? "50%" : "25%"} cut removes ${pct(D[i].lost[s])} of the expert work`)); hit.addEventListener("mouseleave", hide); });
  const last = pts[pts.length - 1];
  el("text", { x: last[0] + 10, y: last[1] + 4, class: "ink" }, ls).textContent = (s ? "50% cut" : "25% cut") + ", " + pct(D[NL - 1].lost[s], 0);
});
</script></body></html>
"""
