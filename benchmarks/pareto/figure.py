"""A static, dependency-free view of the CPU measurements for the README."""
from html import escape
from math import ceil, floor, log10

from .analysis import frontier
from .compare import NAMES, label
from .nine import GRID
from .presets import PRESETS
from .view import CONTROLS, tables

TEAL = "#00776c"
BLUE = "#3858ab"
MUTED = "#616b7b"
INK = "#172e3c"


def place(name, x, y, occupied):
    """Look for free space adjacent to the point. Leave crowded labels in the table."""
    width, height = 8.8 * len(name) + 4, 20
    for gap in (12, 28, 45):
        for dx, dy in [(gap, -height/2), (-width-gap, -height/2),
                       (-width/2, -height-gap), (-width/2, gap),
                       (gap, -height-gap/2), (-gap-width, -height-gap/2),
                       (gap, gap/2), (-gap-width, gap/2)]:
            a, b = x+dx, y+dy
            c, d = a+width, b+height
            if a < 64 or b < 56 or c > 850 or d > 384:
                continue
            if any(a < r and c > l and b < bottom and d > top for l, top, r, bottom in occupied):
                continue
            occupied.append((a-3, b-2, c+3, d+2))
            return (a+c)/2, (b+d)/2, max(a, min(x, c)), max(b, min(y, d))
    return None


def render(text):
    """Use full precision for the coordinates. Connect the ordinary 0.16 settings only."""
    data = tables(text)[label("main")]
    values = {r["name"]: (r["mean"], r["hits"]) for r in data}
    current = {NAMES[k]: values[NAMES[k]] for k in GRID}
    presets = {NAMES[k]: NAMES[k].split()[1] for k in PRESETS}
    names = {**presets, "Trim 0.15": "Trim 0.15", **{name: name for name in CONTROLS}}
    n = data[0]["n"]
    logs = [log10(t) for t, _ in values.values()]
    rates = [100*h/n for _, h in values.values()]
    left, right = min(logs)-.16, max(logs)+.16
    low = max(0, 5*floor((min(rates)-2)/5))
    high = min(100, 5*ceil((max(rates)+2)/5))

    def x(t):
        return 62 + 778 * (log10(t)-left) / (right-left)

    def y(p):
        return 386 - 325 * (p-low) / (high-low)

    def line(x1, y1, x2, y2, color="#e2e7ea"):
        items.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}"/>')

    def word(a, b, value, color=MUTED, anchor="middle", weight=400):
        items.append(f'<text x="{a:.2f}" y="{b:.2f}" text-anchor="{anchor}" font-weight="{weight}" '
                     f'fill="{color}">{escape(value)}</text>')

    items = ['<svg xmlns="http://www.w3.org/2000/svg" width="864" height="456" viewBox="0 0 864 456" '
             'role="img" aria-labelledby="title desc">',
             '<title id="title">CPU time and valid first-pose recovery</title>',
             f'<desc id="desc">Accuracy on {n:,} cases. Mean time on {data[0]["timed"]:,} shared calls. '
             'Left is faster and higher is more accurate. The line connects the frontier of the 24 '
             'Trim settings. The adjacent tables give numerical results.</desc>',
             '<rect width="864" height="456" rx="12" fill="#ffffff"/>',
             '<g font-family="Arial, Helvetica, sans-serif" font-size="15">']
    word(21, 30, "Valid first poses", INK, "start", 700)
    line(297, 25, 333, 25, TEAL)
    items.append(f'<circle cx="315" cy="25" r="5" fill="{TEAL}"/>')
    word(341, 30, "Trim 0.16", TEAL, "start", 700)
    items.append(f'<circle cx="467" cy="25" r="5" fill="white" stroke="{MUTED}" stroke-width="2"/>')
    word(481, 30, "Box controls", MUTED, "start")
    items.append(f'<rect x="625" y="20" width="10" height="10" rx="1" fill="{BLUE}"/>')
    word(644, 30, "Comparison runs", BLUE, "start")
    for rate in range(low, high+1, 5 if high-low <= 45 else 10):
        line(62, y(rate), 840, y(rate))
        word(51, y(rate)+5, str(rate)+"%", anchor="end")
    last = -100
    for e in range(floor(left), ceil(right)+1):
        for mult in (1, 2, 3, 5):
            secs = 10**e * mult
            v = x(secs)
            if 62 <= v <= 840 and v-last >= 42:
                line(v, 386, v, 392, MUTED)
                word(v, 411, f"{secs:g}")
                last = v
    line(62, 386, 840, 386, MUTED)
    word(451, 441, "Mean seconds per command (log scale)", INK, weight=700)
    points = {k: (x(t), y(100*h/n)) for k, (t, h) in values.items()}
    curve = sorted({points[k] for k in frontier(current)})
    coords = " ".join(f"{a:.2f},{b:.2f}" for a, b in curve)
    items.append(f'<polyline points="{coords}" stroke="{TEAL}" stroke-width="2" fill="none"/>')
    avoid = [(a-8, b-8, a+8, b+8) for a, b in points.values()]
    for (a, b), (c, d) in zip(curve, curve[1:]):
        for i in range(1, 20):
            px, py = a + (c-a)*i/20, b + (d-b)*i/20
            avoid.append((px-2, py-2, px+2, py+2))
    for key in sorted(names, key=lambda k: (k not in presets, -len(names[k]), k)):
        a, b = points[key]
        slot = place(names[key], a, b, avoid)
        if slot:
            tx, ty, ex, ey = slot
            if abs(ey-b) > 1 or abs(ex-a) > 22:
                line(a, b, ex, ey, "#8b99a1")
            word(tx, ty+5, names[key], TEAL if key in presets else BLUE, weight=700)
    for key in sorted(points, key=lambda k: (k in names, k)):
        a, b = points[key]
        t, hits = values[key]
        items.append(f'<g class="measurement"><title>{escape(key)} · {hits:,}/{n:,} · {t:.3f} s</title>')
        if key in current:
            r = 6 if key in presets else 4
            items.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="{r}" fill="{TEAL}" stroke="white"/>')
        elif key.endswith(" · box"):
            items.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="5" fill="white" '
                         f'stroke="{MUTED}" stroke-width="2"/>')
        else:
            items.append(f'<rect x="{a-5.5:.2f}" y="{b-5.5:.2f}" width="11" height="11" rx="1" '
                         f'fill="{BLUE}" stroke="white"/>')
        items.append("</g>")
    return "\n".join([*items, "</g>", "</svg>", ""])
