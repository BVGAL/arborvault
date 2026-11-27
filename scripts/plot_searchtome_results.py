"""Draw the SearchTome v1 result chart of the README from the published summaries.

Writes docs/assets/searchtome-results-light.svg and -dark.svg. No dependency.
"""

from pathlib import Path

from arborvault.searchtome import read_json

PHASE2 = "docs/benchmarks/searchtome-v1/test/summary.json"
FUSION = "docs/benchmarks/searchtome-v1-fusion/test/summary.json"
STAIR = "stair_lora_generate__Qwen--Qwen3-1.7B__a3"
THEMES = {
    "light": {"ink": "#0b0b0b", "soft": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
              "accent": "#2a78d6", "context": "#898781"},
    "dark": {"ink": "#f0efec", "soft": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a",
             "accent": "#3987e5", "context": "#898781"},
}  # fmt: skip
WIDTH, LEFT, SCALE, ROW, BAR, TOP = 860, 214, 400, 44, 22, 62
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def rows():
    phase2, fusion = read_json(PHASE2)["systems"], read_json(FUSION)
    systems = fusion["systems"]

    def value(table, name):
        return table[name]["macro"]["recall@1"]

    over_control = fusion["secondary_control"]["difference"]
    over_bm25 = phase2[STAIR]["versus_bm25_content"]["recall@1"]["difference"]
    return [
        ("STAIR + E5 + BM25", "hybrid with STAIR", value(systems, "rrf_e5_stair_bm25"), True,
         f"+{100 * over_control:.1f} points over the hybrid without STAIR"),
        ("E5 + BM25", "hybrid without STAIR", value(systems, "rrf_e5_bm25"), False, ""),
        ("E5", "dense retrieval", value(systems, "e5_content"), False, ""),
        ("STAIR alone", "reads only the table of contents", value(phase2, STAIR), True,
         f"+{100 * over_bm25:.1f} points over BM25"),
        ("BM25", "keyword search", value(systems, "bm25_content"), False, ""),
    ]  # fmt: skip


def bar(x, y, width, height, color):
    r = 4
    return (
        f'<path d="M{x},{y} h{width - r:.1f} a{r},{r} 0 0 1 {r},{r} v{height - 2 * r} '
        f'a{r},{r} 0 0 1 -{r},{r} h-{width - r:.1f} z" fill="{color}"/>'
    )


def chart(theme):
    c = THEMES[theme]
    data = rows()
    height = TOP + ROW * len(data) + 40
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" '
        f'height="{height}" role="img" aria-labelledby="t d" font-family="{FONT}">',
        '<title id="t">SearchTome v1 test: how often the right section is ranked first</title>',
        '<desc id="d">'
        + "; ".join(f"{name} ({note}) {value:.3f}" for name, note, value, _, _ in data)
        + "</desc>",
        f'<text x="0" y="18" font-size="15" font-weight="600" fill="{c["ink"]}">'
        "Right section ranked first (Recall@1)</text>",
        f'<text x="0" y="38" font-size="12.5" fill="{c["soft"]}">'
        "SearchTome v1 test · 6 textbooks · 413 sections · 6,005 questions</text>",
    ]
    legend_x = WIDTH - 250
    for offset, (label, color) in enumerate((("with STAIR", "accent"), ("without", "context"))):
        x = legend_x + 130 * offset
        out.append(f'<rect x="{x}" y="8" width="12" height="12" rx="2" fill="{c[color]}"/>')
        out.append(
            f'<text x="{x + 18}" y="18.5" font-size="12.5" fill="{c["soft"]}">{label}</text>'
        )
    bottom = TOP + ROW * len(data)
    for tick in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        x = LEFT + SCALE * tick
        out.append(
            f'<line x1="{x:.1f}" y1="{TOP - 6}" x2="{x:.1f}" y2="{bottom}" stroke="{c["grid"]}" '
            'stroke-width="1"/>'
        )
        out.append(
            f'<text x="{x:.1f}" y="{bottom + 18}" font-size="11.5" text-anchor="middle" '
            f'fill="{c["muted"]}">{tick:.1f}</text>'
        )
    for index, (name, note, value, with_stair, gain) in enumerate(data):
        y = TOP + ROW * index
        middle = y + ROW / 2
        weight = "600" if with_stair else "400"
        out.append(
            f'<text x="{LEFT - 12}" y="{middle - 2:.1f}" font-size="13.5" font-weight="{weight}" '
            f'text-anchor="end" fill="{c["ink"]}">{name}</text>'
        )
        out.append(
            f'<text x="{LEFT - 12}" y="{middle + 13:.1f}" font-size="11.5" text-anchor="end" '
            f'fill="{c["muted"]}">{note}</text>'
        )
        width = SCALE * value
        color = c["accent"] if with_stair else c["context"]
        out.append(bar(LEFT, middle - BAR / 2, width, BAR, color))
        out.append(
            f'<text x="{LEFT + width + 8:.1f}" y="{middle + 4.5:.1f}" font-size="13.5" '
            f'font-weight="600" fill="{c["ink"]}">{value:.3f}</text>'
        )
        if gain:
            out.append(
                f'<text x="{LEFT + width + 56:.1f}" y="{middle + 4.5:.1f}" font-size="12.5" '
                f'fill="{c["soft"]}">{gain}</text>'
            )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    folder = Path("docs/assets")
    folder.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        path = folder / f"searchtome-results-{theme}.svg"
        path.write_text(chart(theme), encoding="utf-8", newline="\n")
        print(path)


if __name__ == "__main__":
    main()
