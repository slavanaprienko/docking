"""Static paired plot for GitHub and a self-contained results file for the release."""

from html import escape
import json
from math import ceil
from xml.etree import ElementTree

from .config import DEFAULTS, PANELS_BY_NAME, REFERENCE, ROOT, SUFFIX, name, is_trim, mode, fraction, flags
from .results import frontier_keys


def reference(data):
    """Draw the paired comparison only for cases with a reference ligand."""
    pairs = [(data[k + SUFFIX], data[k]) for k in DEFAULTS]
    n = pairs[0][0].n
    if not all(b.n == g.n == g.guided == n and not b.guided for b, g in pairs):
        raise ValueError("Use the same cross-docks with a reference ligand in every row")
    top = max(10, ceil(max(r.percent for pair in pairs for r in pair) / 10) * 10)
    left, right = 147, 774

    def x(rate):
        return round(left + (right - left) * rate / top, 2)

    def text(px, y, value, size=15, weight=450, color="#172c3c", anchor="start"):
        return (
            f'<text x="{px}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{anchor}">{escape(str(value))}</text>'
        )

    blue, green, muted = "#2859b0", "#06664f", "#4d6273"
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="990" height="405" viewBox="0 0 990 405" '
        'role="img" aria-labelledby="title description">',
        '<title id="title">Valid first poses with and without a reference ligand</title>',
        f'<desc id="description">Same boxes for {n:,} paired cross-docks. '
        + " ".join(f"{name(g.key)} goes from {b.percent:.1f}% to {g.percent:.1f}%." for b, g in pairs)
        + "</desc>",
        '<rect x="1" y="1" width="988" height="403" rx="14" fill="#ffffff" stroke="#d1dce3"/>',
        '<g font-family="system-ui, -apple-system, sans-serif" style="font-variant-numeric:tabular-nums">',
        text(31, 44, "What does the reference ligand add?", 24, 670),
        text(31, 74, f"Valid first poses on {n:,} cross-docks with identical search boxes", 16, 450, muted),
        '<circle cx="38" cy="109" r="6" fill="white" stroke="#2859b0" stroke-width="3"/>',
        text(55, 114, "Box only", 15, 600, blue),
        '<rect x="170" y="102" width="14" height="14" rx="2" fill="#06664f"/>',
        text(194, 114, "Reference ligand", 15, 600, green),
        text(947, 114, "Net change", 15, 600, muted, "end"),
    ]
    for value in range(0, top + 1, 10):
        at = x(value)
        out.append(f'<line x1="{at}" x2="{at}" y1="141" y2="358" stroke="#e3eaef"/>')
        out.append(text(at, 383, f"{value}%", 13, 440, muted, "middle"))
    for i, (b, g) in enumerate(pairs):
        y = 165 + i * 57
        a, z = x(b.percent), x(g.percent)
        out.extend(
            [
                text(31, y + 6, name(g.key).removeprefix("Trim "), 17, 610),
                f'<line x1="{a}" x2="{z}" y1="{y}" y2="{y}" stroke="#8bafbb" stroke-width="5" stroke-linecap="round"/>',
                f'<circle cx="{a}" cy="{y}" r="6" fill="white" stroke="{blue}" stroke-width="3"/>',
                f'<rect x="{z - 7}" y="{y - 7}" width="14" height="14" rx="2" fill="{green}"/>',
                text(
                    min(a, z) - 15,
                    y + 5,
                    f"{(b if a <= z else g).percent:.1f}%",
                    15,
                    600,
                    blue if a <= z else green,
                    "end",
                ),
                text(
                    max(a, z) + 15,
                    y + 5,
                    f"{(g if a <= z else b).percent:.1f}%",
                    15,
                    600,
                    green if a <= z else blue,
                ),
                text(947, y + 5, f"{g.hits - b.hits:+,} hits", 16, 610, "#172c3c", "end"),
            ]
        )
    out.append("</g></svg>")
    document = "\n".join(out) + "\n"
    ElementTree.fromstring(document)
    return document


def interactive(groups, processor):
    panels = {}
    for panel, values in groups.items():
        leaders = frontier_keys(values)
        rows = []
        for k, r in values.items():
            product = is_trim(k)
            guided = mode(k) == REFERENCE
            rows.append(
                dict(
                    key=k,
                    engine=name(k),
                    trim=product,
                    reference=guided,
                    kind="ref" if guided else "box" if product else "other",
                    preset=k.removesuffix(SUFFIX) in DEFAULTS,
                    budget=fraction(k) if product else "",
                    flags=flags(k) if product else "",
                    n=r.n,
                    hits=r.hits,
                    near=r.near,
                    errors=r.errors,
                    timed=r.timed,
                    mean=r.mean,
                    median=r.median,
                    p95=r.p95,
                    guided=r.guided,
                    frontier=k in leaders,
                )
            )
        panels[panel] = dict(title=PANELS_BY_NAME[panel], rows=rows)
    template = (ROOT / "viewer.html.in").read_text(encoding="utf-8")
    data = json.dumps(panels, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return template.replace("{{CPU}}", escape(processor)).replace("{{PANELS}}", data)
