"""Animated README banner (self-hosted SVG, light and dark), no external assets.

    python scripts/make_banner.py

Writes assets/banner-light.svg and assets/banner-dark.svg. The sun crosses the sky in a
12 s loop (SMIL animation, rendered by GitHub in <img>); building and tree shadows swing
from west to east as it moves, and a dashed walking route runs along the street. The
scene is decorative: it shows the idea, not data.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
W, H = 1200, 300
GROUND = 245  # street level (y)
DUR = "12s"
# (left x, width, height) of buildings; (x, crown radius, trunk height) of trees
BUILDINGS = [(640, 50, 110), (712, 40, 70), (900, 60, 130), (1012, 46, 90)]
TREES = [(820, 22, 38), (1110, 20, 34)]
K = (1.1, 0.06, -1.1)  # shadow length per unit height: morning, noon, evening

THEMES = {
    "light": {
        "sky0": "#d8ecf8",
        "sky1": "#fdf3df",
        "ground": "#d9d2c3",
        "street": "#c7bfae",
        "bld": ["#5b6b7d", "#7a8899", "#4b5a6b", "#6a7a8c"],
        "win": "#fdf3df",
        "tree": "#2e8b57",
        "trunk": "#7a5a3a",
        "shadow": "#1b2633",
        "shadow_op": "0.28",
        "sun": "#E69F00",
        "route": "#0072B2",
        "title": "#1b2633",
        "text": "#3b4a5a",
    },
    "dark": {
        "sky0": "#0d1117",
        "sky1": "#1b2433",
        "ground": "#2a2f38",
        "street": "#343a45",
        "bld": ["#8796a8", "#9fadbd", "#77879a", "#8f9db0"],
        "win": "#f0d28a",
        "tree": "#3fae74",
        "trunk": "#9b7a58",
        "shadow": "#000000",
        "shadow_op": "0.55",
        "sun": "#F0B429",
        "route": "#56B4E9",
        "title": "#e6edf3",
        "text": "#9fb0c2",
    },
}


def _shadow_points(x0: float, x1: float, h: float, k: float) -> str:
    d = k * h
    return f"{x0},{GROUND} {x1},{GROUND} {x1 + d:.1f},{GROUND + 16} {x0 + d:.1f},{GROUND + 16}"


def _anim_points(x0: float, x1: float, h: float) -> str:
    vals = ";".join(_shadow_points(x0, x1, h, k) for k in K)
    return (
        f'<animate attributeName="points" dur="{DUR}" repeatCount="indefinite" '
        f'keyTimes="0;0.5;1" values="{vals}"/>'
    )


FADE = (
    f'<animate attributeName="opacity" dur="{DUR}" repeatCount="indefinite" '
    'keyTimes="0;0.08;0.92;1" values="0;1;1;0"/>'
)


def banner(t: dict) -> str:
    p = []
    p.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
        f'height="{H}" role="img" aria-labelledby="t d">'
    )
    p.append("<title id='t'>solar-shade-router</title>")
    p.append(
        "<desc id='d'>Animated banner: the sun crosses the sky over a street with buildings "
        "and trees, their shadows swing from one side to the other, and a dashed walking "
        "route runs along the street.</desc>"
    )
    p.append(
        "<defs><linearGradient id='sky' x1='0' y1='0' x2='0' y2='1'>"
        f"<stop offset='0' stop-color='{t['sky0']}'/><stop offset='1' stop-color='{t['sky1']}'/>"
        "</linearGradient><clipPath id='frame'>"
        f"<rect width='{W}' height='{H}' rx='18'/></clipPath></defs>"
    )
    p.append("<g clip-path='url(#frame)'>")
    p.append(f"<rect width='{W}' height='{H}' fill='url(#sky)'/>")
    # sun on an arc from east (left) to west (right)
    p.append(
        f"<circle r='18' fill='{t['sun']}'>"
        f"<animateMotion dur='{DUR}' repeatCount='indefinite' "
        "path='M560,118 Q880,-70 1185,118'/>" + FADE + "</circle>"
    )
    p.append(f"<rect x='0' y='{GROUND}' width='{W}' height='{H - GROUND}' fill='{t['ground']}'/>")
    p.append(f"<rect x='580' y='{GROUND + 18}' width='620' height='22' fill='{t['street']}'/>")
    # shadows first, so buildings and trees are drawn on top
    p.append(f"<g fill='{t['shadow']}' fill-opacity='{t['shadow_op']}'>")
    for x, w, h in BUILDINGS:
        p.append(
            f"<polygon points='{_shadow_points(x, x + w, h, K[0])}'>"
            + _anim_points(x, x + w, h)
            + FADE
            + "</polygon>"
        )
    for x, r, trunk in TREES:
        hh = trunk + r
        p.append(
            f"<polygon points='{_shadow_points(x - r, x + r, hh, K[0])}'>"
            + _anim_points(x - r, x + r, hh)
            + FADE
            + "</polygon>"
        )
    p.append("</g>")
    for i, (x, w, h) in enumerate(BUILDINGS):
        p.append(
            f"<rect x='{x}' y='{GROUND - h}' width='{w}' height='{h}' fill='{t['bld'][i % 4]}'/>"
        )
        for wy in range(GROUND - h + 12, GROUND - 14, 22):  # windows
            for wx in (x + 8, x + w - 18):
                p.append(
                    f"<rect x='{wx}' y='{wy}' width='10' height='9' fill='{t['win']}' "
                    "fill-opacity='0.7'/>"
                )
    for x, r, trunk in TREES:
        p.append(
            f"<rect x='{x - 3}' y='{GROUND - trunk}' width='6' height='{trunk}' "
            f"fill='{t['trunk']}'/>"
        )
        p.append(f"<circle cx='{x}' cy='{GROUND - trunk - r + 6}' r='{r}' fill='{t['tree']}'/>")
    # dashed walking route along the street, dashes moving
    p.append(
        f"<line x1='590' y1='{GROUND + 29}' x2='1190' y2='{GROUND + 29}' "
        f"stroke='{t['route']}' stroke-width='4' stroke-linecap='round' "
        "stroke-dasharray='14 10'><animate attributeName='stroke-dashoffset' "
        "from='0' to='-48' dur='1.2s' repeatCount='indefinite'/></line>"
    )
    font = "font-family='Segoe UI, Helvetica, Arial, sans-serif'"
    p.append(
        f"<text x='48' y='112' {font} font-size='44' font-weight='700' "
        f"fill='{t['title']}'>solar-shade-router</text>"
    )
    p.append(
        f"<text x='50' y='152' {font} font-size='20' fill='{t['text']}'>"
        "Shade-aware walking routes from open data</text>"
    )
    p.append(
        f"<text x='50' y='184' {font} font-size='15' fill='{t['text']}'>"
        "Dhaka, Bangladesh | Sentinel-2 | OpenStreetMap</text>"
    )
    p.append("</g></svg>")
    return "\n".join(p) + "\n"


def main() -> None:
    out = ROOT / "assets"
    out.mkdir(exist_ok=True)
    for name, theme in THEMES.items():
        f = out / f"banner-{name}.svg"
        f.write_text(banner(theme), encoding="utf-8", newline="\n")
        print("wrote", f)


if __name__ == "__main__":
    main()
