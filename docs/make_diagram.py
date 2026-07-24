"""Generate ``docs/architecture.svg`` from a declarative node list.

Keeping the diagram in code means it stays in step with the graph: if a node is
added in ``rpa/graph.py``, it is added here too and the picture is regenerated
with ``python docs/make_diagram.py``.
"""

from __future__ import annotations

from pathlib import Path

INK = "#10203a"
SOFT = "#4a5a72"
RULE = "#d3dae3"
WASH = "#f1f4f8"
MARK = "#b3261e"
PASS = "#1e6f50"

WIDTH = 1000
BOX_W = 360
BOX_H = 62
GAP = 34
LEFT = (WIDTH - BOX_W) / 2
TOP = 70

# (title, subtitle, kind)
NODES = [
    ("Input", "PDF file · URL (arXiv aware) · raw text", "io"),
    ("Boss Agent — intake", "load, split into sections, extract metadata, delegate", "boss"),
    ("Paper Analyzer", "methodology · experiments · findings · evidence", "agent"),
    ("Review Agent — analysis", "validators + rubric  ·  score \u2265 threshold ?", "review"),
    ("Summary Generator", "executive summary, 150–200 words", "agent"),
    ("Review Agent — summary", "word count is a hard check  ·  score \u2265 threshold ?", "review"),
    ("Citation Extractor", "structured reference list · key works flagged", "agent"),
    ("Review Agent — citations", "entries matched to the source  ·  score \u2265 threshold ?", "review"),
    ("Key Insights  (bonus)", "takeaways · implications · applications · open questions", "agent"),
    ("Review Agent — insights", "specificity check  ·  score \u2265 threshold ?", "review"),
    ("Boss Agent — combine", "assemble approved outputs, audit trail and run statistics", "boss"),
    ("Research brief", "Markdown + JSON, with a quality-control appendix", "io"),
]

FILLS = {"io": "#ffffff", "boss": INK, "agent": WASH, "review": "#ffffff"}
STROKES = {"io": INK, "boss": INK, "agent": INK, "review": PASS}
TEXT = {"io": INK, "boss": "#ffffff", "agent": INK, "review": INK}
SUBTEXT = {"io": SOFT, "boss": "#c8d2e0", "agent": SOFT, "review": SOFT}


def build() -> str:
    height = int(TOP + len(NODES) * (BOX_H + GAP) + 40)
    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
        f'width="{WIDTH}" height="{height}" font-family="IBM Plex Sans, Segoe UI, sans-serif">',
        f'<rect width="{WIDTH}" height="{height}" fill="#ffffff"/>',
        "<defs>",
        f'<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK}"/></marker>',
        f'<marker id="arrow-red" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{MARK}"/></marker>',
        "</defs>",
        f'<text x="40" y="40" font-size="20" font-weight="600" fill="{INK}">'
        f"Research Paper Analyzer — agent workflow (LangGraph)</text>",
    ]

    positions: list[float] = []
    for index, (title, subtitle, kind) in enumerate(NODES):
        y = TOP + index * (BOX_H + GAP)
        positions.append(y)
        radius = 4 if kind != "io" else 26
        out.append(
            f'<rect x="{LEFT}" y="{y}" width="{BOX_W}" height="{BOX_H}" rx="{radius}" '
            f'fill="{FILLS[kind]}" stroke="{STROKES[kind]}" stroke-width="1.6"/>'
        )
        out.append(
            f'<text x="{WIDTH/2}" y="{y + 26}" font-size="14.5" font-weight="600" '
            f'text-anchor="middle" fill="{TEXT[kind]}">{_escape(title)}</text>'
        )
        out.append(
            f'<text x="{WIDTH/2}" y="{y + 45}" font-size="11.5" text-anchor="middle" '
            f'fill="{SUBTEXT[kind]}">{_escape(subtitle)}</text>'
        )

        if index < len(NODES) - 1:
            start = y + BOX_H
            end = y + BOX_H + GAP
            colour = PASS if kind == "review" else INK
            out.append(
                f'<line x1="{WIDTH/2}" y1="{start}" x2="{WIDTH/2}" y2="{end - 2}" '
                f'stroke="{colour}" stroke-width="1.6" marker-end="url(#arrow)"/>'
            )
            if kind == "review":
                out.append(
                    f'<text x="{WIDTH/2 + 10}" y="{start + 22}" font-size="10.5" '
                    f'fill="{PASS}">approve</text>'
                )

    # Retry arcs: every review node loops back to the agent above it.
    for index, (_, _, kind) in enumerate(NODES):
        if kind != "review":
            continue
        review_y = positions[index]
        agent_y = positions[index - 1]
        x_left = LEFT
        bend = LEFT - 110
        out.append(
            f'<path d="M {x_left} {review_y + BOX_H / 2} H {bend} V {agent_y + BOX_H / 2} '
            f'H {x_left - 2}" fill="none" stroke="{MARK}" stroke-width="1.5" '
            f'stroke-dasharray="5 4" marker-end="url(#arrow-red)"/>'
        )
        out.append(
            f'<text x="{bend - 8}" y="{(review_y + agent_y) / 2 + BOX_H / 2}" font-size="10.5" '
            f'text-anchor="end" fill="{MARK}">revise</text>'
        )
        out.append(
            f'<text x="{bend - 8}" y="{(review_y + agent_y) / 2 + BOX_H / 2 + 14}" font-size="10" '
            f'text-anchor="end" fill="{SOFT}">max 2 retries</text>'
        )

    # Fatal path from the analysis reviewer.
    analysis_review_y = positions[3]
    box_x = LEFT + BOX_W + 60
    out.append(
        f'<path d="M {LEFT + BOX_W} {analysis_review_y + BOX_H / 2} H {box_x - 2}" fill="none" '
        f'stroke="{MARK}" stroke-width="1.5" stroke-dasharray="5 4" marker-end="url(#arrow-red)"/>'
    )
    out.append(
        f'<rect x="{box_x}" y="{analysis_review_y + 6}" width="180" height="50" rx="4" '
        f'fill="#ffffff" stroke="{MARK}" stroke-width="1.4"/>'
    )
    out.append(
        f'<text x="{box_x + 90}" y="{analysis_review_y + 26}" font-size="11.5" font-weight="600" '
        f'text-anchor="middle" fill="{MARK}">abort run</text>'
    )
    out.append(
        f'<text x="{box_x + 90}" y="{analysis_review_y + 42}" font-size="10" text-anchor="middle" '
        f'fill="{SOFT}">retries spent, no analysis</text>'
    )

    # Legend.
    legend_y = TOP + len(NODES) * (BOX_H + GAP) + 6
    out.append(
        f'<text x="40" y="{legend_y}" font-size="11" fill="{SOFT}">'
        f"Solid line: approved output flows on.  Dashed red: reviewer sends the draft back with "
        f"feedback, bounded by the retry budget.</text>"
    )
    out.append("</svg>")
    return "\n".join(out)


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


if __name__ == "__main__":
    target = Path(__file__).with_name("architecture.svg")
    target.write_text(build(), encoding="utf-8")
    print(f"wrote {target} ({target.stat().st_size} bytes)")
