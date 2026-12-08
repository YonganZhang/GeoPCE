#!/usr/bin/env python3
"""Compile flagship pure-CSS single-clock animated & static SVGs for the GeoPCE GitHub portal.

Outputs (written to assets/):
    assets/logo_animated.svg   Animated GeoPCE brand lockup with Darcy streamline sprites & thermal pulse
    assets/overview.svg        Single-clock animated GeoPCE 4-stage closed-loop architecture
    assets/discovery.svg       Single-clock animated Case 0675 (4+1) dipole rotation & 20-yr cooling audit
    assets/results.svg         Single-clock animated 115-reservoir blind benchmark sweep & scoreboard
    assets/tasks.svg           Clean static research landscape & 1,200-realization dataset taxonomy
    assets/badge_*.svg         High-contrast custom vector nameplate badges with crisp vector icons

Strict engineering invariants:
- Single-clock pure-CSS @keyframes compiled via Python Timeline(cycle, prefix)
- ZERO SMIL (<animate>) and ZERO <script> (100% GitHub <img> sandbox compliant)
- Light / dark dual semantic palette via :root + @media (prefers-color-scheme: dark)
- Graceful @media (prefers-reduced-motion: reduce) static fallback
- Embedded WOFF2 @font-face (Plus Jakarta Sans + JetBrains Mono) for deterministic cross-OS metrics
"""
from __future__ import annotations

import base64
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORTAL_ROOT = HERE.parent
ASSETS = PORTAL_ROOT / "assets"
FONTS = ASSETS / "fonts"

DATA = json.loads((ASSETS / "figure_data.json").read_text(encoding="utf-8"))

SANS_B64 = base64.b64encode((FONTS / "plus-jakarta-sans-latin.woff2").read_bytes()).decode("ascii")
MONO_B64 = base64.b64encode((FONTS / "jetbrains-mono-latin.woff2").read_bytes()).decode("ascii")
GREEK_B64 = base64.b64encode((FONTS / "jetbrains-mono-greek.woff2").read_bytes()).decode("ascii")

FONT_SANS = "'GeoSans', 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
FONT_MONO = "'GeoMono', 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

THEME_CSS = f"""
  @font-face {{
    font-family: 'GeoSans';
    src: url('data:font/woff2;base64,{SANS_B64}') format('woff2');
    font-weight: 400 800;
    font-style: normal;
  }}
  @font-face {{
    font-family: 'GeoMono';
    src: url('data:font/woff2;base64,{MONO_B64}') format('woff2');
    font-weight: 400 700;
    font-style: normal;
  }}
  @font-face {{
    font-family: 'GeoMono';
    src: url('data:font/woff2;base64,{GREEK_B64}') format('woff2');
    font-weight: 400 700;
    font-style: normal;
    unicode-range: U+0370-03FF, U+2200-22FF;
  }}
  :root {{
    --bg: #FCFBF7;
    --surface: #F4F1E8;
    --card: #FFFFFF;
    --faint: #EAE5D7;
    --grid: #EBE6D8;
    --dot: #DAD2BE;
    --line: #DDD6C4;
    --line-strong: #C5BCAE;
    --text: #182026;
    --ink-2: #394150;
    --muted: #646D7C;
    --other: #7D8594;
    --blue: #1D4ED8;
    --blue-soft: #EBF1FE;
    --blue-rim: #B8CCF8;
    --teal: #0D9488;
    --teal-soft: #E6F7F5;
    --teal-rim: #9CE0D9;
    --crimson: #B91C1C;
    --crimson-soft: #FCECEC;
    --crimson-rim: #F0B4B4;
    --amber: #B45309;
    --amber-soft: #FEF3E2;
    --amber-rim: #F3C88B;
    --rock-core: #FDE6C4;
    --rock-mid: #F9F1DF;
    --rock-edge: #EFE6D0;
    --streak: #F6DADA;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #0D1117;
      --surface: #151B23;
      --card: #1B222C;
      --faint: #232C38;
      --grid: #202833;
      --dot: #262F3D;
      --line: #2D3644;
      --line-strong: #434F62;
      --text: #E6EDF3;
      --ink-2: #C4CDD8;
      --muted: #8B949E;
      --other: #7A8390;
      --blue: #58A6FF;
      --blue-soft: #13253E;
      --blue-rim: #254B80;
      --teal: #2DD4BF;
      --teal-soft: #112B2A;
      --teal-rim: #1F5753;
      --crimson: #F87171;
      --crimson-soft: #32181B;
      --crimson-rim: #692B30;
      --amber: #F59E0B;
      --amber-soft: #312110;
      --amber-rim: #6A4618;
      --rock-core: #2D2418;
      --rock-mid: #1C2129;
      --rock-edge: #151920;
      --streak: #311D21;
    }}
  }}
  text {{ font-family: {FONT_SANS}; fill: var(--text); }}
  .mono {{ font-family: {FONT_MONO}; font-variant-numeric: tabular-nums; }}
  .muted {{ fill: var(--muted); }}
  .ink2 {{ fill: var(--ink-2); }}
  .card {{ fill: var(--card); stroke: var(--line); stroke-width: 1.2; }}
  .surface {{ fill: var(--surface); stroke: var(--line); stroke-width: 1.2; }}
  .arrow {{ stroke: var(--line-strong); stroke-width: 1.7; fill: none; marker-end: url(#arr-muted); }}
  @media (prefers-reduced-motion: reduce) {{
    * {{
      animation: none !important;
      transition: none !important;
    }}
  }}
"""


def esc(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def text_width(text: str, size: float, bold: bool = False, mono: bool = False) -> float:
    if mono:
        return len(text) * size * 0.61
    narrow = set("ilj.,:;'|!()[]I1 ")
    wide = set("mwMW@%—")
    units = sum(
        0.31 if c in narrow else 0.88 if c in wide else 0.68 if (c.isupper() or c.isdigit()) else 0.56
        for c in text
    )
    return units * size * (1.08 if bold else 1.0)


class Timeline:
    """Single-clock pure-CSS @keyframes compiler (zero SMIL, zero JS)."""

    def __init__(self, cycle: float, prefix: str) -> None:
        self.cycle = cycle
        self.prefix = prefix
        self.rules: list[str] = []
        self.count = 0

    def pct(self, seconds: float) -> str:
        p = max(0.0, min(100.0, 100.0 * seconds / self.cycle))
        return f"{p:.3f}%"

    def anim(self, frames: list[tuple[float, str]], extra: str = "", timing: str = "linear") -> str:
        self.count += 1
        name = f"{self.prefix}{self.count}"
        ordered = sorted(frames, key=lambda f: f[0])
        dedup: list[tuple[float, str]] = []
        for t, css in ordered:
            pt = self.pct(t)
            if dedup and self.pct(dedup[-1][0]) == pt:
                dedup[-1] = (t, css)
            else:
                dedup.append((t, css))
        body = " ".join(f"{self.pct(t)} {{ {css} }}" for t, css in dedup)
        self.rules.append(f"@keyframes {name}k {{ {body} }}")
        self.rules.append(f".{name} {{ animation: {name}k {self.cycle}s {timing} infinite; {extra} }}")
        return name

    def dash_flow(self, distance: float, extra: str = "") -> str:
        """Continuous dash drift synced strictly to an integer multiple on self.cycle."""
        return self.anim([(0.0, f"stroke-dashoffset: {distance:.1f}"), (self.cycle, "stroke-dashoffset: 0")], extra)

    def css(self) -> str:
        return "\n  ".join(self.rules)


def window(tl: Timeline, start: float, end: float, on: str, off: str, fade: float = 0.22) -> list[tuple[float, str]]:
    return [
        (0.0, off),
        (max(0.0, start - 0.002), off),
        (min(tl.cycle, start + fade), on),
        (min(tl.cycle, end), on),
        (min(tl.cycle, end + fade), off),
        (tl.cycle, off),
    ]


def windows(tl: Timeline, spans: list[tuple[float, float]], on: str, off: str, fade: float = 0.18) -> list[tuple[float, str]]:
    frames: list[tuple[float, str]] = [(0.0, off)]
    for s, e in spans:
        frames += [
            (max(0.0, s - 0.002), off),
            (min(tl.cycle, s + fade), on),
            (min(tl.cycle, e), on),
            (min(tl.cycle, e + fade), off),
        ]
    frames.append((tl.cycle, off))
    return frames


def hold_from(tl: Timeline, start: float, on: str, off: str, fade: float = 0.25) -> list[tuple[float, str]]:
    return [
        (0.0, off),
        (max(0.0, start - 0.002), off),
        (min(tl.cycle - 0.4, start + fade), on),
        (tl.cycle - 0.35, on),
        (tl.cycle, off),
    ]


def moving_dot(
    tl: Timeline,
    points: list[tuple[float, float]],
    times: list[float],
    color_var: str,
    r: float = 5.6,
) -> str:
    first, last = times[0], times[-1]

    def at(p: tuple[float, float]) -> str:
        return f"transform: translate({p[0]:.1f}px, {p[1]:.1f}px)"

    move = [(0.0, at(points[0])), (max(0.0, first - 0.003), at(points[0]))]
    move += [(t, at(p)) for t, p in zip(times, points)]
    move += [(min(tl.cycle, last + 0.003), at(points[-1])), (tl.cycle, at(points[-1]))]
    vis = tl.anim(
        [
            (0.0, "opacity: 0"),
            (max(0.0, first - 0.003), "opacity: 0"),
            (first + 0.07, "opacity: 1"),
            (max(first + 0.09, last - 0.07), "opacity: 1"),
            (last, "opacity: 0"),
            (tl.cycle, "opacity: 0"),
        ]
    )
    pos = tl.anim(move)
    return (
        f'<g class="{vis}"><circle r="{r}" class="{pos}" '
        f'style="fill: var({color_var}); stroke: var(--card); stroke-width: 2"/></g>'
    )


def playhead(tl: Timeline, x0: float, x1: float, y0: float, y1: float, t0: float, t1: float, opacity: float = 0.48) -> str:
    cls = tl.anim(
        [
            (0.0, "transform: translateX(0px); opacity: 0"),
            (max(0.0, t0 - 0.02), "transform: translateX(0px); opacity: 0"),
            (t0, f"transform: translateX(0px); opacity: {opacity}"),
            (t1, f"transform: translateX({x1 - x0:.1f}px); opacity: {opacity}"),
            (tl.cycle - 0.35, f"transform: translateX({x1 - x0:.1f}px); opacity: 0.18"),
            (tl.cycle, "transform: translateX(0px); opacity: 0"),
        ]
    )
    return (
        f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y1:.1f}" class="{cls}" '
        f'style="stroke: var(--blue); stroke-width: 1.4; stroke-dasharray: 3 2"/>'
    )


def drawn_path(
    tl: Timeline,
    points: list[tuple[float, float]],
    x0: float,
    x1: float,
    t0: float,
    t1: float,
    style: str,
) -> str:
    lengths = [0.0]
    for a, b in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.dist(a, b))
    total = lengths[-1] or 1.0

    def when(x: float) -> float:
        return t0 + (t1 - t0) * max(0.0, min(1.0, (x - x0) / max(1e-6, x1 - x0)))

    frames: list[tuple[float, float]] = [(0.0, total)]
    last_t = 0.0
    for (x, _), run in zip(points, lengths):
        t = max(when(x), last_t + 0.008)
        frames.append((t, max(0.0, total - run)))
        last_t = t
    frames += [(tl.cycle - 0.35, 0.0), (tl.cycle - 0.03, total), (tl.cycle, total)]
    cls = tl.anim([(t, f"stroke-dashoffset: {off:.1f}") for t, off in frames])
    t_vis = when(points[0][0])
    vis = tl.anim(
        [
            (0.0, "opacity: 0"),
            (max(0.0, t_vis - 0.003), "opacity: 0"),
            (t_vis + 0.05, "opacity: 1"),
            (tl.cycle - 0.04, "opacity: 1"),
            (tl.cycle, "opacity: 0"),
        ]
    )
    d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in points)
    return (
        f'<g class="{vis}"><path d="{d}" class="{cls}" '
        f'style="{style}; stroke-dasharray: {total + 3:.1f} {total + 3:.1f}"/></g>'
    )


def common_defs(extra_defs: str = "") -> str:
    markers = []
    for key, var in (("muted", "--line-strong"), ("blue", "--blue"), ("teal", "--teal"), ("crimson", "--crimson"), ("amber", "--amber")):
        markers.append(
            f'<marker id="arr-{key}" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
            f'<path d="M1,1.4 L8.6,5 L1,8.6 Z" style="fill: var({var})"/></marker>'
        )
    rock_grad = (
        '<radialGradient id="rockGlow" cx="50%" cy="50%" r="62%">'
        '<stop offset="0%" stop-color="var(--rock-core)"/>'
        '<stop offset="62%" stop-color="var(--rock-mid)"/>'
        '<stop offset="100%" stop-color="var(--rock-edge)"/>'
        "</radialGradient>"
        '<pattern id="warmDots" width="16" height="16" patternUnits="userSpaceOnUse">'
        '<circle cx="2" cy="2" r="0.85" fill="var(--dot)"/>'
        "</pattern>"
    )
    return "".join(markers) + rock_grad + extra_defs


def svg_doc(width: int, height: int, title: str, css: str, body: str, extra_defs: str = "", rx: int = 16) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{esc(title)}">\n'
        f"  <title>{esc(title)}</title>\n"
        f"  <defs>{common_defs(extra_defs)}</defs>\n"
        f"  <style>{THEME_CSS}\n  {css}\n  </style>\n"
        f'  <rect x="0.75" y="0.75" width="{width - 1.5:.2f}" height="{height - 1.5:.2f}" rx="{rx}" '
        f'style="fill: var(--bg); stroke: var(--line-strong); stroke-width: 1.25"/>\n'
        f"{body}\n"
        f"</svg>\n"
    )


def pill(x: float, y: float, w: float, h: float, text: str, tone: str = "blue", mono: bool = True, fs: float = 10.8) -> str:
    tones = {
        "blue": ("--blue-soft", "--blue-rim", "--blue"),
        "teal": ("--teal-soft", "--teal-rim", "--teal"),
        "crimson": ("--crimson-soft", "--crimson-rim", "--crimson"),
        "amber": ("--amber-soft", "--amber-rim", "--amber"),
        "muted": ("--faint", "--line", "--ink-2"),
    }
    bg, rim, fg = tones[tone]
    cls = ' class="mono"' if mono else ""
    return (
        f'<g>'
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h / 2:.1f}" '
        f'style="fill: var({bg}); stroke: var({rim}); stroke-width: 1.1"/>'
        f'<text x="{x + w / 2:.1f}" y="{y + h / 2 + fs * 0.35:.1f}" text-anchor="middle"{cls} '
        f'style="font-size: {fs}px; font-weight: 700; fill: var({fg})">{esc(text)}</text>'
        f"</g>"
    )


def check_badge(cx: float, cy: float, r: float = 9.0, color: str = "--teal") -> str:
    return (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" style="fill: var({color})"/>'
        f'<path d="M{cx - r * 0.44:.1f} {cy:.1f} l{r * 0.32:.1f} {r * 0.34:.1f} l{r * 0.56:.1f} {-r * 0.64:.1f}" '
        f'style="fill: none; stroke: var(--card); stroke-width: 2.1; stroke-linecap: round; stroke-linejoin: round"/>'
    )


def cross_badge(cx: float, cy: float, r: float = 9.0, color: str = "--crimson") -> str:
    d = r * 0.36
    return (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" style="fill: var({color})"/>'
        f'<path d="M{cx - d:.1f} {cy - d:.1f} L{cx + d:.1f} {cy + d:.1f} M{cx + d:.1f} {cy - d:.1f} L{cx - d:.1f} {cy + d:.1f}" '
        f'style="fill: none; stroke: var(--card); stroke-width: 2.1; stroke-linecap: round"/>'
    )


def fig_header(title: str, subtitle: str, y: float = 36.0) -> str:
    sx = 26 + text_width(title, 18.0, bold=True) + 14
    return (
        f'<text x="26" y="{y:.1f}" style="font-size: 18px; font-weight: 800; letter-spacing: -0.02em">{esc(title)}</text>'
        f'<text x="{sx:.1f}" y="{y:.1f}" class="muted" style="font-size: 12.6px; font-weight: 500">{esc(subtitle)}</text>'
    )


# ==================================================================================================
# 0. Animated Logo Lockup (assets/logo_animated.svg)
# ==================================================================================================

def build_logo_animated() -> str:
    W, H, T = 920, 152, 8.0
    tl = Timeline(T, "lg")
    out: list[str] = []

    out.append('<rect x="2" y="2" width="440" height="148" rx="16" fill="url(#warmDots)" opacity="0.65"/>')

    # Left Subsurface Geothermal 4+1 Emblem (x=24..140, y=18..134, center=(82, 76))
    cx, cy = 82.0, 76.0
    out.append(
        '<rect x="24" y="18" width="116" height="116" rx="24" '
        'style="fill: url(#rockGlow); stroke: var(--line-strong); stroke-width: 1.4"/>'
    )
    # Subtle 3D geological strata contours inside emblem
    out.append(
        '<path d="M30 98 C56 88, 106 106, 134 94" style="fill: none; stroke: var(--line-strong); stroke-width: 1; opacity: 0.55"/>'
        '<path d="M30 56 C58 66, 104 46, 134 58" style="fill: none; stroke: var(--line-strong); stroke-width: 1; opacity: 0.55"/>'
    )
    # High-perm streak accent (top-left toward center)
    out.append(
        '<path d="M42 36 C56 42, 68 56, 78 72 C68 78, 52 60, 38 46 Z" style="fill: var(--streak); opacity: 0.85"/>'
    )

    # Thermal core pulsing aura
    halo_cls = tl.anim(
        [
            (0.0, "opacity: 0.55; transform: scale(0.92)"),
            (2.0, "opacity: 0.95; transform: scale(1.06)"),
            (4.0, "opacity: 0.60; transform: scale(0.94)"),
            (6.0, "opacity: 1.00; transform: scale(1.08)"),
            (8.0, "opacity: 0.55; transform: scale(0.92)"),
        ],
        "transform-box: fill-box; transform-origin: center;",
    )
    out.append(
        f'<circle cx="{cx}" cy="{cy}" r="24" class="{halo_cls}" '
        f'style="fill: var(--teal-soft); stroke: var(--teal); stroke-width: 1.3; stroke-dasharray: 3 2.5"/>'
    )

    # Outer neural-operator calibration ring
    ring_cls = tl.dash_flow(88.0)
    out.append(
        f'<circle cx="{cx}" cy="{cy}" r="44" class="{ring_cls}" '
        f'style="fill: none; stroke: var(--blue); stroke-width: 1.1; stroke-dasharray: 6 5; opacity: 0.55"/>'
    )

    # 4 Darcy streamlines from corner injectors to central producer
    stream_fast = tl.dash_flow(72.0)
    stream_slow = tl.dash_flow(36.0)
    # I1 (throttled crimson)
    out.append(
        f'<path d="M46 40 C58 48, 68 58, 76 70" class="{stream_slow}" '
        f'style="fill: none; stroke: var(--crimson); stroke-width: 1.65; stroke-dasharray: 4 5"/>'
    )
    # I2, I3, I4 (active dipole blue/teal)
    out.append(
        f'<path d="M118 40 C106 48, 96 58, 88 70" class="{stream_fast}" '
        f'style="fill: none; stroke: var(--blue); stroke-width: 2.0; stroke-dasharray: 6 4"/>'
    )
    out.append(
        f'<path d="M46 112 C58 104, 68 94, 76 82" class="{stream_fast}" '
        f'style="fill: none; stroke: var(--teal); stroke-width: 2.0; stroke-dasharray: 6 4"/>'
    )
    out.append(
        f'<path d="M118 112 C106 104, 96 94, 88 82" class="{stream_fast}" '
        f'style="fill: none; stroke: var(--blue); stroke-width: 2.0; stroke-dasharray: 6 4"/>'
    )

    # Orbiting Darcy fluid packet sprites gliding into P1
    out.append(moving_dot(tl, [(118, 40), (103, 53), (88, 69)], [0.4, 1.4, 2.4], "--blue", r=3.8))
    out.append(moving_dot(tl, [(46, 112), (61, 99), (76, 83)], [2.6, 3.6, 4.6], "--teal", r=3.8))
    out.append(moving_dot(tl, [(118, 112), (103, 99), (88, 83)], [4.8, 5.8, 6.8], "--blue", r=3.8))

    # Corner injector nodes + central P1 wellhead
    for ix, iy, col, bg in (
        (46, 40, "--crimson", "--crimson-soft"),
        (118, 40, "--blue", "--blue-soft"),
        (46, 112, "--teal", "--teal-soft"),
        (118, 112, "--blue", "--blue-soft"),
    ):
        out.append(f'<circle cx="{ix}" cy="{iy}" r="5.2" style="fill: var({bg}); stroke: var({col}); stroke-width: 1.7"/>')

    out.append(f'<circle cx="{cx}" cy="{cy}" r="10.5" style="fill: var(--teal); stroke: var(--card); stroke-width: 2.2"/>')
    out.append(
        f'<text x="{cx}" y="{cy + 3.4}" text-anchor="middle" class="mono" '
        f'style="font-size: 9.2px; font-weight: 700; fill: #FFFFFF">P1</text>'
    )

    # Right Flagship Lockup (x=164..896)
    dot_pulse = tl.anim([(0.0, "opacity: 0.45"), (4.0, "opacity: 1"), (8.0, "opacity: 0.45")])
    out.append(f'<rect x="164" y="27" width="8" height="8" rx="2" class="{dot_pulse}" style="fill: var(--crimson)"/>')
    out.append(
        '<text x="179" y="35" class="mono muted" style="font-size: 10.8px; font-weight: 700; letter-spacing: 0.06em">'
        "PETROLEUM SCIENCE · AUTONOMOUS SUBSURFACE AI</text>"
    )
    out.append(pill(748, 20, 148, 22, "OPEN-SCIENCE v1.0", "teal", mono=True, fs=10.0))

    # Wordmark + primary architectural badge
    out.append(
        '<text x="162" y="84" style="font-size: 44px; font-weight: 800; letter-spacing: -0.035em">GeoPCE</text>'
    )
    out.append(pill(362, 57, 326, 26, "PHYSICS-COUPLED NEURAL OPERATOR AGENT", "blue", mono=True, fs=10.6))
    out.append(pill(698, 57, 198, 26, "~0.18 s / 20-YR 4D (>1,100×)", "amber", mono=True, fs=10.4))

    # Crisp 1-line positioning descriptor
    out.append(
        '<text x="164" y="108" class="ink2" style="font-size: 12.8px; font-weight: 600">'
        "Directed 3D Darcy Advection · Whole-Reservoir Pore-Volume Mass Closure · Safety-Calibrated Multi-Well Control</text>"
    )

    # Bottom live sprite telemetry strip
    out.append('<line x1="164" y1="119" x2="896" y2="119" style="stroke: var(--line); stroke-width: 1"/>')
    metrics = [
        (164, "--blue", "1.50% T · 0.40% P MRE", "(115 blind)"),
        (422, "--crimson", "−19.3% Peak Cooling", "(3.27→2.64 °C)"),
        (672, "--teal", "30 / 30 DARTS Safe", "(≤10 °C, ≤35 MPa)"),
    ]
    for mx, col, bold_t, sub_t in metrics:
        out.append(f'<circle cx="{mx + 5}" cy="133.5" r="3.6" class="{dot_pulse}" style="fill: var({col})"/>')
        out.append(
            f'<text x="{mx + 14}" y="137.5" style="font-size: 10.8px">'
            f'<tspan class="mono" style="font-weight: 700; fill: var({col})">{esc(bold_t)}</tspan>'
            f'<tspan class="muted" style="font-size: 10.4px"> {esc(sub_t)}</tspan></text>'
        )

    return svg_doc(
        W,
        H,
        "GeoPCE animated logo: 4+1 subsurface Darcy streamline emblem and key lifecycle geothermal metrics",
        tl.css(),
        "\n".join(out),
        rx=18,
    )


# ==================================================================================================
# 1. Overview Causal Closed Loop (assets/overview.svg)
# ==================================================================================================

def build_overview() -> str:
    W, H, T = 1160, 524, 16.0
    tl = Timeline(T, "ov")
    out: list[str] = []
    under: list[str] = []

    out.append(
        fig_header(
            "How GeoPCE Works",
            "Directed 3D Darcy coupling, V_p mass closure & safety-calibrated control (~0.18 s)",
        )
    )
    out.append(pill(864, 18, 136, 24, "42.86M (+0.21%)", "blue", mono=True, fs=10.4))
    out.append(pill(1008, 18, 126, 24, "30 / 30 Safe", "teal", mono=True, fs=10.4))

    # Top 18-Channel 4D Tensor Strip (x=24..1136, y=54..96)
    sy, sh = 54, 42
    out.append(f'<rect x="24" y="{sy}" width="1112" height="{sh}" rx="10" class="surface"/>')
    out.append(
        f'<text x="38" y="{sy + 26}" class="mono" style="font-size: 12.4px; font-weight: 700; fill: var(--blue)">'
        f"4D Input X (18 ch) =</text>"
    )
    sx0 = 204.0
    seg = (1128.0 - sx0) / 4.0
    tensor_parts = [
        ("k, φ", "3D Geology (80×80×5)", "--blue"),
        ("P₀, T₀", "1,700–3,400 m State", "--teal"),
        ("M_well", "1+1 · 1+4 · 2+2 · 4+1", "--ink-2"),
        ("q_inj(t)", "20-Yr Well Schedule", "--amber"),
    ]
    for i, (sym, desc, col) in enumerate(tensor_parts):
        bx = sx0 + i * seg
        lit = tl.anim(window(tl, 0.25 + 0.32 * i, 1.25 + 0.32 * i, "opacity: 1", "opacity: 0", 0.16))
        out.append(
            f'<rect x="{bx + 4:.1f}" y="{sy + 5}" width="{seg - 8:.1f}" height="{sh - 10}" rx="7" '
            f'class="{lit}" style="fill: var(--card); stroke: var(--blue-rim)"/>'
        )
        if i > 0:
            out.append(f'<line x1="{bx:.1f}" y1="{sy + 9}" x2="{bx:.1f}" y2="{sy + sh - 9}" style="stroke: var(--line); stroke-width: 1"/>')
        out.append(
            f'<text x="{bx + 14:.1f}" y="{sy + 25.5}" class="mono" style="font-size: 12.2px; font-weight: 700; fill: var({col})">{esc(sym)}</text>'
        )
        dx = bx + 18 + text_width(sym, 12.2, mono=True)
        out.append(f'<text x="{dx:.1f}" y="{sy + 25.5}" class="ink2" style="font-size: 11.8px; font-weight: 600">{esc(desc)}</text>')

    # Stage geometry (4 cards across x=24..1136, y=114..364)
    top, ph = 114.0, 250.0
    c1x, c1w = 24.0, 232.0
    c2x, c2w = 286.0, 304.0
    c3x, c3w = 620.0, 244.0
    c4x, c4w = 894.0, 242.0
    mid_y = 239.0
    lane_y = 386.0

    # Schedule timeline for 2 CEM-MPC closed-loop rollouts:
    # Rollout 1 (aggressive schedule -> blocked by +5.73 °C buffer at 7.4s -> feedback to Stage 1)
    # Rollout 2 (dipole-rotated schedule -> passes safety buffer at 13.4s -> 30/30 DARTS verified)
    s1_spans = [(1.4, 2.7), (8.6, 9.8)]
    s2_spans = [(2.8, 4.7), (9.9, 11.5)]
    s3_spans = [(4.8, 6.4), (11.6, 12.9)]
    s4_spans = [(6.5, 8.0), (13.0, 15.2)]

    def stage_card(x: float, w: float, num: str, title: str, color: str, spans: list[tuple[float, float]]) -> None:
        halo = tl.anim(windows(tl, spans, "opacity: 1", "opacity: 0", 0.16))
        out.append(
            f'<rect x="{x - 3.5:.1f}" y="{top - 3.5:.1f}" width="{w + 7:.1f}" height="{ph + 7:.1f}" rx="17" '
            f'class="{halo}" style="fill: none; stroke: var({color}); stroke-width: 2.2; stroke-opacity: 0.38"/>'
        )
        out.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="{w:.1f}" height="{ph:.1f}" rx="14" class="card"/>')
        out.append(
            f'<rect x="{x:.1f}" y="{top:.1f}" width="{w:.1f}" height="{ph:.1f}" rx="14" '
            f'style="fill: none; stroke: var({color}); stroke-opacity: 0.52; stroke-width: 1.35"/>'
        )
        out.append(
            f'<rect x="{x + 14:.1f}" y="{top + 13:.1f}" width="22" height="20" rx="5" '
            f'style="fill: var({color}-soft); stroke: var({color}-rim)"/>'
        )
        out.append(
            f'<text x="{x + 25:.1f}" y="{top + 27:.1f}" text-anchor="middle" class="mono" '
            f'style="font-size: 11px; font-weight: 700; fill: var({color})">{num}</text>'
        )
        out.append(
            f'<text x="{x + 43:.1f}" y="{top + 27.5:.1f}" style="font-size: 13.8px; font-weight: 800">{esc(title)}</text>'
        )

    stage_card(c1x, c1w, "01", "18-Ch 4D Inputs", "--blue", s1_spans)
    stage_card(c2x, c2w, "02", "Directed Darcy U-FNO", "--blue", s2_spans)
    stage_card(c3x, c3w, "03", "V_p Closure & ORC", "--teal", s3_spans)
    stage_card(c4x, c4w, "04", "Calibrated CEM-MPC", "--amber", s4_spans)

    # Top tensor feed arrow into Stage 1
    out.append(f'<path d="M140 {sy + sh} V{top - 3}" class="arrow"/>')

    # --- Inside Stage 1: Layered 3D 80x80x5 Reservoir + Dynamic Multi-Well Schedule Bars ---
    rx1, ry1, rw1, rh1 = c1x + 14, top + 44, c1w - 28, 114
    out.append(f'<rect x="{rx1}" y="{ry1}" width="{rw1}" height="{rh1}" rx="9" style="fill: url(#rockGlow); stroke: var(--line)"/>')
    # 3 stacked grid planes hint
    for layer_idx in range(3):
        ly = ry1 + 22 + layer_idx * 28
        out.append(
            f'<rect x="{rx1 + 14 + layer_idx * 6}" y="{ly}" width="{rw1 - 40}" height="20" rx="4" '
            f'style="fill: var(--card); fill-opacity: 0.58; stroke: var(--line-strong); stroke-width: 0.9"/>'
        )
    out.append(f'<text x="{rx1 + 12}" y="{ry1 + 16}" class="mono muted" style="font-size: 10px; font-weight: 600">80×80×5 hexahedral grid</text>')
    out.append(f'<circle cx="{rx1 + 48}" cy="{ry1 + 60}" r="4.5" style="fill: var(--crimson)"/>')
    out.append(f'<circle cx="{rx1 + 154}" cy="{ry1 + 60}" r="4.5" style="fill: var(--blue)"/>')
    out.append(f'<circle cx="{rx1 + 101}" cy="{ry1 + 64}" r="6" style="fill: var(--teal); stroke: var(--card); stroke-width: 1.5"/>')
    out.append(f'<text x="{rx1 + 12}" y="{ry1 + 104}" class="mono ink2" style="font-size: 10px">k(x): 51.3–230 mD · 20 yr</text>')

    # Schedule bars box inside Stage 1 (updates from aggressive uniform -> rotated dipole at t=8.7s!)
    bx1, by1, bw1, bh1 = c1x + 14, top + 168, c1w - 28, 68
    out.append(f'<rect x="{bx1}" y="{by1}" width="{bw1}" height="{bh1}" rx="8" style="fill: var(--surface); stroke: var(--line)"/>')
    out.append(f'<text x="{bx1 + 10}" y="{by1 + 16}" class="mono ink2" style="font-size: 10.2px; font-weight: 700">q_inj(t) · [0.70, 1.30]×</text>')
    well_bars = [
        ("I1", 0.96, 0.52, "--crimson"),
        ("I2", 0.88, 0.90, "--blue"),
        ("I3", 0.86, 0.86, "--teal"),
        ("I4", 0.84, 0.88, "--blue"),
    ]
    for wi, (wname, scale_try1, scale_try2, wcol) in enumerate(well_bars):
        wy = by1 + 24 + wi * 10
        out.append(f'<text x="{bx1 + 10}" y="{wy + 7}" class="mono muted" style="font-size: 8.8px">{wname}</text>')
        bar_cls = tl.anim(
            [
                (0.0, "transform: scaleX(0.2)"),
                (1.5, f"transform: scaleX({scale_try1})"),
                (8.5, f"transform: scaleX({scale_try1})"),
                (9.2, f"transform: scaleX({scale_try2})"),
                (15.6, f"transform: scaleX({scale_try2})"),
                (16.0, "transform: scaleX(0.2)"),
            ],
            "transform-box: fill-box; transform-origin: left center;",
        )
        out.append(
            f'<rect x="{bx1 + 28}" y="{wy + 1}" width="{bw1 - 42}" height="6" rx="3" class="{bar_cls}" '
            f'style="fill: var({wcol}); opacity: 0.85"/>'
        )

    # --- Inside Stage 2: Directed Darcy U-FNO (Pressure -> Stop-Grad Darcy Gate -> Upwind Thermal) ---
    p_box_x, p_box_y, p_box_w, p_box_h = c2x + 16, top + 44, c2w - 32, 62
    out.append(
        f'<rect x="{p_box_x}" y="{p_box_y}" width="{p_box_w}" height="{p_box_h}" rx="9" '
        f'style="fill: var(--blue-soft); stroke: var(--blue-rim); stroke-width: 1.2"/>'
    )
    out.append(
        f'<text x="{p_box_x + 12}" y="{p_box_y + 22}" style="font-size: 12.6px; font-weight: 800; fill: var(--blue)">'
        f"Pressure Branch P̂(x, t)</text>"
    )
    out.append(
        f'<text x="{p_box_x + 12}" y="{p_box_y + 41}" class="mono ink2" style="font-size: 10.4px">'
        f"4D Fourier + 3D Skip · 0.40% P MRE</text>"
    )
    out.append(
        f'<text x="{p_box_x + 12}" y="{p_box_y + 55}" class="mono muted" style="font-size: 9.8px">'
        f"Near-well P RMSE: 0.137 MPa (−8.9%)</text>"
    )

    # Directed Darcy Advection & Stop-Gradient Gate (y=106..162 inside Stage 2)
    gate_y = p_box_y + p_box_h + 24
    cx2 = c2x + c2w / 2
    flow_cls = tl.dash_flow(48.0)
    out.append(
        f'<line x1="{cx2 - 58}" y1="{p_box_y + p_box_h + 2}" x2="{cx2 - 58}" y2="{gate_y + 24}" '
        f'class="{flow_cls}" style="stroke: var(--blue); stroke-width: 2.1; stroke-dasharray: 5 4" marker-end="url(#arr-blue)"/>'
    )
    out.append(pill(c2x + 20, gate_y - 12, 152, 24, "v_D = −(k/μ)∇P, S_cum", "blue", mono=True, fs=10.0))
    out.append(pill(c2x + 178, gate_y - 12, 110, 24, "stop-grad ∇_P=0", "crimson", mono=True, fs=9.8))

    # Upwind Thermal Branch
    t_box_y, t_box_h = p_box_y + p_box_h + 52, 76
    out.append(
        f'<rect x="{p_box_x}" y="{t_box_y}" width="{p_box_w}" height="{t_box_h}" rx="9" '
        f'style="fill: var(--teal-soft); stroke: var(--teal-rim); stroke-width: 1.2"/>'
    )
    out.append(
        f'<text x="{p_box_x + 12}" y="{t_box_y + 22}" style="font-size: 12.6px; font-weight: 800; fill: var(--teal)">'
        f"Upwind Thermal Branch Ť(x, t)</text>"
    )
    out.append(
        f'<text x="{p_box_x + 12}" y="{t_box_y + 41}" class="mono ink2" style="font-size: 10.4px">'
        f"Pre/Post-FFT Darcy · 1.50% T MRE</text>"
    )
    out.append(
        f'<text x="{p_box_x + 12}" y="{t_box_y + 58}" class="mono" style="font-size: 10.2px; font-weight: 700; fill: var(--teal)">'
        f"−19.9% Mass · −16.1% Energy PDE</text>"
    )

    # --- Inside Stage 3: Parameter-Free V_p Mass Closure & Surface ORC ---
    chips3 = [
        ("Whole-Reservoir V_p Closure", "0 params · 0.20–0.36 kg/s err", "--teal"),
        ("IAPWS-IF97 Wellbore Lift", "Step-wise P–T–h fluid state", "--blue"),
        ("8 MWth ORC & Pump Drag", "100% ordinal NPV rank match", "--teal"),
    ]
    for k, (ctitle, csub, ccol) in enumerate(chips3):
        cy3 = top + 46 + k * 66
        spans_k = [(s + 0.35 * k, e) for s, e in s3_spans]
        lit_k = tl.anim(windows(tl, spans_k, "opacity: 1", "opacity: 0", 0.14))
        out.append(
            f'<rect x="{c3x + 14}" y="{cy3}" width="{c3w - 28}" height="52" rx="9" '
            f'style="fill: var(--surface); stroke: var(--line)"/>'
        )
        out.append(
            f'<rect x="{c3x + 14}" y="{cy3}" width="{c3w - 28}" height="52" rx="9" class="{lit_k}" '
            f'style="fill: var({ccol}-soft); stroke: var({ccol}); stroke-width: 1.35"/>'
        )
        out.append(
            f'<text x="{c3x + 26}" y="{cy3 + 21}" style="font-size: 12px; font-weight: 750">{esc(ctitle)}</text>'
        )
        out.append(
            f'<text x="{c3x + 26}" y="{cy3 + 39}" class="mono muted" style="font-size: 10px">{esc(csub)}</text>'
        )
        if k < 2:
            out.append(
                f'<line x1="{c3x + c3w / 2}" y1="{cy3 + 52}" x2="{c3x + c3w / 2}" y2="{cy3 + 64}" '
                f'style="stroke: var(--line-strong); stroke-width: 1.4" marker-end="url(#arr-muted)"/>'
            )

    # --- Inside Stage 4: Safety-Calibrated CEM-MPC Agent ---
    sx4, sy4, sw4 = c4x + 14, top + 46, c4w - 28
    out.append(
        f'<rect x="{sx4}" y="{sy4}" width="{sw4}" height="76" rx="9" '
        f'style="fill: var(--amber-soft); stroke: var(--amber-rim); stroke-width: 1.2"/>'
    )
    out.append(
        f'<text x="{sx4 + 12}" y="{sy4 + 21}" style="font-size: 12.2px; font-weight: 800; fill: var(--amber)">'
        f"123-Case Safety Buffer</text>"
    )
    out.append(
        f'<text x="{sx4 + 12}" y="{sy4 + 40}" class="mono ink2" style="font-size: 10.1px">'
        f"δ_ΔT = +5.73 °C · δ_P = +0.77 MPa</text>"
    )
    out.append(
        f'<text x="{sx4 + 12}" y="{sy4 + 58}" class="mono muted" style="font-size: 9.4px">'
        f"Ceiling: ≤4.27 °C · ≤34.23 MPa</text>"
    )

    # Rolling candidate gate box (shows Try 1 rejected -> Try 2 dipole accepted!)
    ay4 = sy4 + 88
    out.append(
        f'<rect x="{sx4}" y="{ay4}" width="{sw4}" height="100" rx="9" '
        f'style="fill: var(--surface); stroke: var(--line)"/>'
    )
    out.append(
        f'<text x="{sx4 + 12}" y="{ay4 + 20}" style="font-size: 11.8px; font-weight: 750">Rolling CEM Policy Gate</text>'
    )
    # State A: Aggressive schedule rejected (6.8..8.5s)
    rej_cls = tl.anim(window(tl, 6.8, 8.6, "opacity: 1", "opacity: 0", 0.14))
    out.append(
        f'<g class="{rej_cls}">'
        f'<rect x="{sx4 + 10}" y="{ay4 + 30}" width="{sw4 - 20}" height="58" rx="7" '
        f'style="fill: var(--crimson-soft); stroke: var(--crimson-rim)"/>'
        f"{cross_badge(sx4 + 28, ay4 + 59, r=8.5)}"
        f'<text x="{sx4 + 44}" y="{ay4 + 53}" style="font-size: 11.2px; font-weight: 700; fill: var(--crimson)">Aggressive Static</text>'
        f'<text x="{sx4 + 44}" y="{ay4 + 71}" class="mono" style="font-size: 10px; fill: var(--crimson)">&gt;4.27 °C buffer → REJECT</text>'
        f"</g>"
    )
    # State B: Dipole rotation accepted (13.1..15.5s)
    acc_cls = tl.anim(window(tl, 13.1, 15.6, "opacity: 1", "opacity: 0", 0.14))
    out.append(
        f'<g class="{acc_cls}">'
        f'<rect x="{sx4 + 10}" y="{ay4 + 30}" width="{sw4 - 20}" height="58" rx="7" '
        f'style="fill: var(--teal-soft); stroke: var(--teal-rim)"/>'
        f"{check_badge(sx4 + 28, ay4 + 59, r=8.5)}"
        f'<text x="{sx4 + 44}" y="{ay4 + 53}" style="font-size: 11.2px; font-weight: 700; fill: var(--teal)">Dipole Rotation</text>'
        f'<text x="{sx4 + 44}" y="{ay4 + 71}" class="mono" style="font-size: 10px; fill: var(--teal)">2.64 °C ≤ 4.27 °C → PASS</text>'
        f"</g>"
    )
    # State C: Idle scanning text when neither reject nor accept is active
    idle_cls = tl.anim(
        [
            (0.0, "opacity: 1"),
            (6.75, "opacity: 1"),
            (6.95, "opacity: 0"),
            (8.65, "opacity: 0"),
            (8.85, "opacity: 1"),
            (13.05, "opacity: 1"),
            (13.25, "opacity: 0"),
            (15.55, "opacity: 0"),
            (15.75, "opacity: 1"),
            (16.0, "opacity: 1"),
        ]
    )
    out.append(
        f'<g class="{idle_cls}">'
        f'<text x="{sx4 + 12}" y="{ay4 + 52}" class="mono muted" style="font-size: 10.3px">Batch rollout: 28–55 s GPU</text>'
        f'<text x="{sx4 + 12}" y="{ay4 + 70}" class="mono muted" style="font-size: 10.3px">10,000 multi-well plans</text>'
        f"</g>"
    )

    # Inter-stage forward arrows + labels
    for x_start, x_end, lbl in (
        (c1x + c1w + 2, c2x - 3, "4D X"),
        (c2x + c2w + 2, c3x - 3, "P̂, Ť"),
        (c3x + c3w + 2, c4x - 3, "NPV"),
    ):
        out.append(f'<path d="M{x_start:.1f} {mid_y:.1f} H{x_end:.1f}" class="arrow"/>')
        out.append(
            f'<text x="{(x_start + x_end) / 2:.1f}" y="{mid_y - 8:.1f}" text-anchor="middle" '
            f'class="mono muted" style="font-size: 9.4px; font-weight: 600">{lbl}</text>'
        )

    # Closed-loop feedback rail under the 4 cards (Stage 4 -> Stage 1)
    fb_x4 = c4x + c4w * 0.5
    fb_x1 = c1x + c1w * 0.5
    out.append(
        f'<path d="M{fb_x4:.1f} {top + ph + 2:.1f} V{lane_y:.1f} H{fb_x1:.1f} V{top + ph + 4:.1f}" '
        f'class="arrow" style="stroke-dasharray: 5 4"/>'
    )
    out.append(
        f'<rect x="438" y="{lane_y - 10:.1f}" width="296" height="20" rx="10" style="fill: var(--bg); stroke: var(--line)"/>'
        f'<text x="586" y="{lane_y + 3.5:.1f}" text-anchor="middle" class="mono ink2" style="font-size: 10.3px; font-weight: 600">'
        f"closed-loop multi-well policy update q_inj(t)</text>"
    )

    # Moving packet dots across the causal pipeline (2 rollouts on single clock)
    for t_in, is_pass in ((2.5, False), (9.6, True)):
        under.append(
            moving_dot(
                tl,
                [(c1x + c1w - 10, mid_y), (c2x + 14, mid_y)],
                [t_in, t_in + 0.35],
                "--blue",
            )
        )
        under.append(
            moving_dot(
                tl,
                [(c2x + c2w - 10, mid_y), (c3x + 14, mid_y)],
                [t_in + 2.0, t_in + 2.35],
                "--teal",
            )
        )
        under.append(
            moving_dot(
                tl,
                [(c3x + c3w - 10, mid_y), (c4x + 14, mid_y)],
                [t_in + 3.7, t_in + 4.05],
                "--teal",
            )
        )
        fb_t = 7.9 if not is_pass else 14.3
        fb_col = "--crimson" if not is_pass else "--teal"
        under.append(
            moving_dot(
                tl,
                [(fb_x4, top + ph - 4), (fb_x4, lane_y), (fb_x1, lane_y), (fb_x1, top + ph - 4)],
                [fb_t, fb_t + 0.14, fb_t + 0.65, fb_t + 0.80],
                fb_col,
            )
        )

    # Bottom Single-Clock Rollout & Safety Verification Timeline Band (y=414..506)
    by0, by1 = 422.0, 492.0
    ax0, ax1 = 274.0, 1118.0
    p0, p1 = 1.6, 14.8

    out.append(f'<rect x="24" y="410" width="1112" height="98" rx="12" class="surface"/>')
    out.append(f'<text x="40" y="438" style="font-size: 13.2px; font-weight: 800">CEM-MPC Rollout Ledger</text>')
    out.append(f'<text x="40" y="457" class="mono muted" style="font-size: 10.6px">~0.18 s / 20-yr trajectory</text>')
    out.append(f'<text x="40" y="475" class="mono ink2" style="font-size: 10.6px; font-weight: 600">&gt;1,100× vs. 206 s DARTS</text>')
    out.append(f'<text x="40" y="493" class="mono" style="font-size: 10.4px; font-weight: 700; fill: var(--teal)">~0.5 GPU-h / 10,000 plans</text>')

    def at_x(t: float) -> float:
        return ax0 + (ax1 - ax0) * max(0.0, min(1.0, (t - p0) / (p1 - p0)))

    # Safe policy value step curve climbing across CEM generations
    out.append(f'<line x1="{ax0}" y1="{by1}" x2="{ax1}" y2="{by1}" style="stroke: var(--line-strong); stroke-width: 1.2"/>')
    out.append(
        f'<line x1="{ax0}" y1="{by0 + 12}" x2="{ax1}" y2="{by0 + 12}" '
        f'style="stroke: var(--teal); stroke-width: 1.1; stroke-dasharray: 4 3"/>'
    )
    out.append(
        f'<text x="{ax0 + 6}" y="{by0 + 8}" class="mono" style="font-size: 9.8px; font-weight: 700; fill: var(--teal)">'
        f"Safety-verified Pareto frontier (≤4.27 °C buffered ceiling · ≤35 MPa BHP)</text>"
    )

    t_step1, t_step2 = 5.4, 13.2
    y_lv0, y_lv1, y_lv2 = by1 - 8, by1 - 32, by0 + 22
    step_pts = [
        (ax0, y_lv0),
        (at_x(t_step1), y_lv0),
        (at_x(t_step1), y_lv1),
        (at_x(t_step2), y_lv1),
        (at_x(t_step2), y_lv2),
        (ax1, y_lv2),
    ]
    out.append(
        drawn_path(
            tl,
            step_pts,
            ax0,
            ax1,
            p0,
            p1,
            "fill: none; stroke: var(--blue); stroke-width: 2.5; stroke-linejoin: round",
        )
    )
    out.append(playhead(tl, ax0, ax1, by0 + 4, by1, p0, p1, 0.55))

    for frac, lbl in ((0.0, "Init static"), (0.35, "Gen 1 (buffered)"), (0.60, "Boundary reject ×"), (0.88, "Dipole policy ✓")):
        tx = ax0 + (ax1 - ax0) * frac
        out.append(f'<line x1="{tx:.1f}" y1="{by1}" x2="{tx:.1f}" y2="{by1 + 4}" style="stroke: var(--line-strong)"/>')
        anchor = "start" if frac == 0.0 else ("end" if frac > 0.85 else "middle")
        out.append(
            f'<text x="{tx:.1f}" y="{by1 + 13}" text-anchor="{anchor}" class="mono muted" style="font-size: 9.6px">{lbl}</text>'
        )

    done_note = tl.anim(hold_from(tl, 13.4, "opacity: 1", "opacity: 0", 0.25))
    out.append(
        f'<g class="{done_note}">'
        f'<text x="760" y="{by0 + 28:.1f}" text-anchor="middle" class="mono" '
        f'style="font-size: 10.6px; font-weight: 700; fill: var(--teal)">'
        f"✓ Verified in 30 / 30 independent open-DARTS 20-yr replays</text></g>"
    )

    out[1:1] = under
    return svg_doc(
        W,
        H,
        "GeoPCE causal loop: 18-channel 4D inputs, directed Darcy U-FNO, pore-volume mass closure and ORC, and safety-calibrated CEM-MPC",
        tl.css(),
        "\n".join(out),
    )


# ==================================================================================================
# 2. Case 0675 Breakthrough-Resistant Control Discovery (assets/discovery.svg)
# ==================================================================================================

def build_discovery() -> str:
    W, H, T = 1160, 508, 18.0
    play = 13.0  # seconds to sweep Year 1 -> Year 20
    tl = Timeline(T, "dc")
    c675 = DATA["case_0675"]
    out: list[str] = []

    def at_yr(yr: float) -> float:
        return play * (yr - 1.0) / 19.0

    out.append(
        fig_header(
            "Case 0675 Discovery · Pressure-Dipole Rotation",
            "Channelized 4+1 reservoir (2,247 m, 51.3–230 mD) · 3.27 → 2.64 °C (−19.3%)",
        )
    )
    out.append(pill(992, 18, 144, 24, "76 / 80 Well-Yrs", "teal", mono=True, fs=10.4))

    # --- Left Panel: 4+1 Subsurface Dipole Field + 4-Well Annual Schedule (x=24, w=416, y=60..488) ---
    lx, ly, lw, lh = 24.0, 60.0, 416.0, 428.0
    out.append(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="14" class="card"/>')
    out.append(f'<text x="{lx + 16}" y="{ly + 24}" style="font-size: 13.8px; font-weight: 800">4+1 Subsurface Dipole Field</text>')

    # Phase indicator badge in top-right of left panel
    phases = [
        ("Yr 1–6 · Throttle I1", (0.0, at_yr(6.5)), "--crimson"),
        ("Yr 7–14 · 3D Sweep", (at_yr(6.5), at_yr(14.5)), "--blue"),
        ("Yr 15–20 · Brake Tail", (at_yr(14.5), T - 0.35), "--teal"),
    ]
    for plbl, (ps, pe), pcol in phases:
        pcls = tl.anim(window(tl, ps, pe, "opacity: 1", "opacity: 0", 0.12))
        out.append(
            f'<g class="{pcls}">'
            f'<rect x="{lx + lw - 156}" y="{ly + 9}" width="140" height="21" rx="10.5" '
            f'style="fill: var({pcol}-soft); stroke: var({pcol}-rim)"/>'
            f'<text x="{lx + lw - 86}" y="{ly + 23}" text-anchor="middle" class="mono" '
            f'style="font-size: 9.8px; font-weight: 700; fill: var({pcol})">{esc(plbl)}</text></g>'
        )

    # Reservoir map box (x=40..424, y=96..288)
    mx, my, mw, mh = lx + 16, ly + 38, lw - 32, 190.0
    pcx, pcy = mx + mw / 2, my + mh / 2
    out.append(f'<rect x="{mx}" y="{my}" width="{mw}" height="{mh}" rx="10" style="fill: url(#rockGlow); stroke: var(--line-strong)"/>')

    # High-permeability streak I1 -> P1
    i1 = (mx + 52, my + 36)
    i2 = (mx + mw - 52, my + 36)
    i3 = (mx + 52, my + mh - 36)
    i4 = (mx + mw - 52, my + mh - 36)
    out.append(
        f'<path d="M{i1[0] - 8} {i1[1] - 6} C{i1[0] + 46} {i1[1] + 4}, {pcx - 36} {pcy - 34}, {pcx - 6} {pcy - 6} '
        f'C{pcx - 28} {pcy + 12}, {i1[0] + 24} {i1[1] + 44}, {i1[0] - 12} {i1[1] + 16} Z" '
        f'style="fill: var(--streak); opacity: 0.9"/>'
    )
    out.append(
        f'<rect x="{mx + 14}" y="{my + 86}" width="92" height="17" rx="4" style="fill: var(--card); stroke: var(--crimson-rim); opacity: 0.94"/>'
        f'<text x="{mx + 60}" y="{my + 98}" text-anchor="middle" class="mono" style="font-size: 9.2px; font-weight: 700; fill: var(--crimson)">230 mD streak</text>'
    )

    # Protective thermal buffer halo around P1
    halo_p1 = tl.anim(
        [(0.0, "opacity: 0.65; transform: scale(0.95)"), (9.0, "opacity: 1; transform: scale(1.06)"), (18.0, "opacity: 0.65; transform: scale(0.95)")],
        "transform-box: fill-box; transform-origin: center;",
    )
    out.append(
        f'<circle cx="{pcx:.1f}" cy="{pcy:.1f}" r="30" class="{halo_p1}" '
        f'style="fill: var(--rock-core); stroke: var(--teal); stroke-width: 1.3; stroke-dasharray: 4 3"/>'
    )

    # Streamlines
    fast_cls = tl.dash_flow(108.0)
    slow_cls = tl.dash_flow(54.0)
    out.append(
        f'<path d="M{i1[0]} {i1[1]} C{i1[0] + 48} {i1[1] + 14}, {pcx - 42} {pcy - 28}, {pcx - 11} {pcy - 8}" '
        f'class="{slow_cls}" style="fill: none; stroke: var(--crimson); stroke-width: 1.7; stroke-dasharray: 4 5"/>'
    )
    for ix, iy, sx_sign, sy_sign, col in (
        (i2[0], i2[1], -1, 1, "--blue"),
        (i3[0], i3[1], 1, -1, "--teal"),
        (i4[0], i4[1], -1, -1, "--blue"),
    ):
        out.append(
            f'<path d="M{ix} {iy} C{ix + sx_sign * 48} {iy + sy_sign * 14}, {pcx - sx_sign * 42} {pcy - sy_sign * 28}, {pcx - sx_sign * 11} {pcy - sy_sign * 8}" '
            f'class="{fast_cls}" style="fill: none; stroke: var({col}); stroke-width: 2.2; stroke-dasharray: 6 4"/>'
        )

    # Moving cold-front fluid dots along off-axis buffered streamlines
    for k_wave in range(3):
        t_base = 0.6 + k_wave * 4.2
        out.append(moving_dot(tl, [i2, ((i2[0] + pcx) / 2, (i2[1] + pcy) / 2 - 6), (pcx + 14, pcy - 10)], [t_base, t_base + 1.1, t_base + 2.2], "--blue", r=4.0))
        out.append(moving_dot(tl, [i3, ((i3[0] + pcx) / 2, (i3[1] + pcy) / 2 + 6), (pcx - 14, pcy + 10)], [t_base + 0.8, t_base + 1.9, t_base + 3.0], "--teal", r=4.0))
        out.append(moving_dot(tl, [i4, ((i4[0] + pcx) / 2 + 6, (i4[1] + pcy) / 2 + 4), (pcx + 14, pcy + 10)], [t_base + 1.5, t_base + 2.6, t_base + 3.7], "--blue", r=4.0))

    # Well markers
    wells_meta = [
        (i1[0], i1[1], "I1", "1.06×→1.11×", "--crimson", "start", 13),
        (i2[0], i2[1], "I2", "1.22×→1.12×", "--blue", "end", -13),
        (i3[0], i3[1], "I3", "1.20×→1.11×", "--teal", "start", 13),
        (i4[0], i4[1], "I4", "1.21×→1.11×", "--blue", "end", -13),
    ]
    for wx, wy, wid, wtxt, wcol, anc, dx in wells_meta:
        out.append(f'<circle cx="{wx}" cy="{wy}" r="8.5" style="fill: var({wcol}-soft); stroke: var({wcol}); stroke-width: 1.9"/>')
        out.append(f'<text x="{wx}" y="{wy + 3.2}" text-anchor="middle" class="mono" style="font-size: 9px; font-weight: 700; fill: var({wcol})">{wid}</text>')
        out.append(f'<text x="{wx + dx}" y="{wy + 3.2}" text-anchor="{anc}" class="mono" style="font-size: 9.2px; font-weight: 700; fill: var({wcol})">{wtxt}</text>')

    out.append(f'<circle cx="{pcx:.1f}" cy="{pcy:.1f}" r="11" style="fill: var(--teal); stroke: var(--card); stroke-width: 2.2"/>')
    out.append(f'<text x="{pcx:.1f}" y="{pcy + 3.5:.1f}" text-anchor="middle" class="mono" style="font-size: 9.6px; font-weight: 700; fill: #FFFFFF">P1</text>')

    # Lower Left Sub-Plot: Real 20-Year 4-Well Injection Multipliers (feedback-4)
    out.append(f'<text x="{lx + 16}" y="312" style="font-size: 12px; font-weight: 800">Well Schedule q_inj(t)</text>')
    out.append(f'<text x="{lx + lw - 16}" y="312" text-anchor="end" class="mono muted" style="font-size: 9.8px">I1 (crimson) vs. I2–I4 (blue/teal)</text>')

    gx0, gx1, gy0, gy1 = lx + 52, lx + lw - 22, 456.0, 328.0
    v_lo, v_hi = 1.00, 1.34

    def gfx(yr: float) -> float:
        return gx0 + (gx1 - gx0) * (yr - 1.0) / 19.0

    def gfy(val: float) -> float:
        return gy0 - (gy0 - gy1) * (val - v_lo) / (v_hi - v_lo)

    out.append(f'<rect x="{gx0}" y="{gy1}" width="{gx1 - gx0}" height="{gy0 - gy1}" rx="4" style="fill: var(--surface); stroke: var(--line)"/>')
    for tick in (1.0, 1.15, 1.30):
        ty = gfy(tick)
        out.append(f'<line x1="{gx0}" y1="{ty:.1f}" x2="{gx1}" y2="{ty:.1f}" style="stroke: var(--grid); stroke-width: 1"/>')
        out.append(f'<text x="{gx0 - 6}" y="{ty + 3.4:.1f}" text-anchor="end" class="mono muted" style="font-size: 9.4px">{tick:.2f}×</text>')
    for yr_t in (1, 5, 10, 15, 20):
        out.append(f'<text x="{gfx(yr_t):.1f}" y="{gy0 + 15}" text-anchor="middle" class="mono muted" style="font-size: 9.4px">Yr {yr_t}</text>')

    inj_arr = c675["agent_inj_multipliers"]
    well_styles = [
        (0, "fill: none; stroke: var(--crimson); stroke-width: 2.3; stroke-linecap: round; stroke-linejoin: round"),
        (1, "fill: none; stroke: var(--blue); stroke-width: 2.1; stroke-linecap: round; stroke-linejoin: round"),
        (2, "fill: none; stroke: var(--teal); stroke-width: 1.8; stroke-dasharray: 4 2"),
    ]
    for w_idx, w_style in well_styles:
        pts = [(gfx(yr), gfy(inj_arr[yr - 1][w_idx])) for yr in range(1, 21)]
        out.append(drawn_path(tl, pts, gx0, gx1, 0.0, play, w_style))
    out.append(playhead(tl, gx0, gx1, gy1, gy0, 0.0, play, 0.50))

    # --- Right Panel: 20-Year Producer Cooling Trajectory & Safety Envelope (x=456, w=680, y=60..488) ---
    rx, ry, rw, rh = 456.0, 60.0, 680.0, 428.0
    out.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="14" class="card"/>')
    out.append(f'<text x="{rx + 20}" y="{ry + 25}" style="font-size: 14.2px; font-weight: 800">20-Year Producer Thermal Drawdown ΔT (open-DARTS Replay)</text>')

    # Live Year 1..20 clock in top-right corner
    for yr in range(1, 21):
        s0 = at_yr(yr)
        s1 = at_yr(yr + 1) if yr < 20 else T - 0.35
        c_yr = tl.anim(
            [
                (0.0, "opacity: 0"),
                (max(0.0, s0 - 0.002), "opacity: 0"),
                (s0 + 0.002, "opacity: 1"),
                (s1, "opacity: 1"),
                (min(T, s1 + 0.002), "opacity: 0"),
                (T, "opacity: 0"),
            ]
        )
        out.append(
            f'<text x="{rx + rw - 20}" y="{ry + 25}" text-anchor="end" class="mono {c_yr}" style="font-size: 12.2px">'
            f'<tspan style="font-weight: 700; fill: var(--blue)">Year {yr:2d}</tspan>'
            f'<tspan class="muted"> / 20</tspan></text>'
        )

    # Legend line
    out.append(
        f'<line x1="{rx + 20}" y1="{ry + 47}" x2="{rx + 40}" y2="{ry + 47}" style="stroke: var(--blue); stroke-width: 3; stroke-linecap: round"/>'
        f'<text x="{rx + 47}" y="{ry + 51}" style="font-size: 11.6px; font-weight: 700">GeoPCE Agent (2.64 °C)</text>'
        f'<line x1="{rx + 224}" y1="{ry + 47}" x2="{rx + 244}" y2="{ry + 47}" style="stroke: var(--other); stroke-width: 2.2; stroke-linecap: round"/>'
        f'<text x="{rx + 251}" y="{ry + 51}" class="ink2" style="font-size: 11.6px; font-weight: 600">Optimal Static (3.27 °C)</text>'
        f'<line x1="{rx + 432}" y1="{ry + 47}" x2="{rx + 452}" y2="{ry + 47}" style="stroke: var(--crimson); stroke-width: 1.9; stroke-dasharray: 5 3"/>'
        f'<text x="{rx + 459}" y="{ry + 51}" class="muted" style="font-size: 11.6px">Unbuffered Exploitation (&gt;10 °C)</text>'
    )

    px0, px1, py0, py1 = rx + 62, rx + rw - 92, 444.0, 128.0
    ymax = 11.5

    def pfx(yr: float) -> float:
        return px0 + (px1 - px0) * (yr - 1.0) / 19.0

    def pfy(dt: float) -> float:
        return py0 - (py0 - py1) * dt / ymax

    # Plot background + Redline hazard zone (>10 °C) + Calibrated safe envelope (<=4.27 °C)
    out.append(f'<rect x="{px0}" y="{py1}" width="{px1 - px0}" height="{py0 - py1}" style="fill: var(--bg); stroke: var(--line)"/>')
    y_red = pfy(10.0)
    y_buf = pfy(4.27)
    out.append(f'<rect x="{px0}" y="{py1}" width="{px1 - px0}" height="{y_red - py1:.1f}" style="fill: var(--crimson-soft); opacity: 0.85"/>')
    out.append(f'<rect x="{px0}" y="{y_buf:.1f}" width="{px1 - px0}" height="{py0 - y_buf:.1f}" style="fill: var(--teal-soft); opacity: 0.36"/>')

    for dt_tick in (0, 2, 4, 6, 8, 10):
        ty = pfy(dt_tick)
        out.append(f'<line x1="{px0}" y1="{ty:.1f}" x2="{px1}" y2="{ty:.1f}" style="stroke: var(--grid); stroke-width: 1"/>')
        out.append(f'<text x="{px0 - 8}" y="{ty + 3.8:.1f}" text-anchor="end" class="mono muted" style="font-size: 10.6px">{dt_tick} °C</text>')

    # Redline & Calibrated Ceiling lines
    out.append(f'<line x1="{px0}" y1="{y_red:.1f}" x2="{px1}" y2="{y_red:.1f}" style="stroke: var(--crimson); stroke-width: 1.5; stroke-dasharray: 6 4"/>')
    out.append(
        f'<text x="{px0 + 10}" y="{y_red - 7:.1f}" class="mono" style="font-size: 10.4px; font-weight: 700; fill: var(--crimson)">'
        f"10.0 °C Engineering Redline Ceiling</text>"
    )
    out.append(f'<line x1="{px0}" y1="{y_buf:.1f}" x2="{px1}" y2="{y_buf:.1f}" style="stroke: var(--teal); stroke-width: 1.4; stroke-dasharray: 5 3"/>')
    out.append(
        f'<text x="{px0 + 10}" y="{y_buf - 7:.1f}" class="mono" style="font-size: 10.2px; font-weight: 700; fill: var(--teal)">'
        f"4.27 °C Calibrated Safety Ceiling (10.0 − 5.73 °C validation buffer)</text>"
    )

    for yr_t in (1, 5, 10, 15, 20):
        out.append(f'<text x="{pfx(yr_t):.1f}" y="{py0 + 18}" text-anchor="middle" class="mono muted" style="font-size: 10.6px">Yr {yr_t}</text>')

    # 3 Trajectories drawn live
    pts_unbuf = [(pfx(yr), pfy(c675["unbuffered_ref_c"][yr - 1])) for yr in range(1, 21)]
    pts_static = [(pfx(yr), pfy(c675["static_drawdown_c"][yr - 1])) for yr in range(1, 21)]
    pts_agent = [(pfx(yr), pfy(c675["agent_drawdown_c"][yr - 1])) for yr in range(1, 21)]

    out.append(drawn_path(tl, pts_unbuf, px0, px1, 0.0, play, "fill: none; stroke: var(--crimson); stroke-width: 1.9; stroke-dasharray: 5 3"))
    out.append(drawn_path(tl, pts_static, px0, px1, 0.0, play, "fill: none; stroke: var(--other); stroke-width: 2.3; stroke-linecap: round"))
    out.append(drawn_path(tl, pts_agent, px0, px1, 0.0, play, "fill: none; stroke: var(--blue); stroke-width: 3.1; stroke-linecap: round"))
    out.append(playhead(tl, px0, px1, py1, py0, 0.0, play, 0.50))

    # Redline breach marker on unbuffered trajectory at Year 16
    breach_cls = tl.anim(hold_from(tl, at_yr(16.0), "opacity: 1", "opacity: 0", 0.2))
    bx_br, by_br = pfx(16.0), pfy(10.08)
    out.append(
        f'<g class="{breach_cls}">'
        f"{cross_badge(bx_br, by_br, r=8.0)}"
        f'<rect x="{bx_br - 224:.1f}" y="{by_br + 12:.1f}" width="214" height="36" rx="7" style="fill: var(--card); stroke: var(--crimson-rim)"/>'
        f'<text x="{bx_br - 214:.1f}" y="{by_br + 27:.1f}" style="font-size: 10.6px; font-weight: 700; fill: var(--crimson)">Unbuffered optimizer collapse</text>'
        f'<text x="{bx_br - 214:.1f}" y="{by_br + 41:.1f}" class="mono muted" style="font-size: 9.6px">Up to 22.36 °C in DARTS replay</text>'
        f"</g>"
    )

    # Milestone Callout 1 (Year 5: Early dipole rotation)
    m1_cls = tl.anim(hold_from(tl, at_yr(5.0), "opacity: 1", "opacity: 0", 0.25))
    out.append(
        f'<g class="{m1_cls}">'
        f'<rect x="{px0 + 14:.1f}" y="{pfy(3.1):.1f}" width="206" height="44" rx="8" style="fill: var(--card); stroke: var(--blue-rim)"/>'
        f'<text x="{px0 + 24:.1f}" y="{pfy(3.1) + 18:.1f}" style="font-size: 11px; font-weight: 750; fill: var(--blue)">① Early Dipole Rotation</text>'
        f'<text x="{px0 + 24:.1f}" y="{pfy(3.1) + 34:.1f}" class="mono muted" style="font-size: 9.8px">Throttles I1 (1.06× vs. 1.22×)</text>'
        f"</g>"
    )

    # Final Year-20 right-hand labels + -19.3% callout
    end_cls = tl.anim(hold_from(tl, play, "opacity: 1", "opacity: 0", 0.25))
    y_st_end = pfy(3.2659)
    y_ag_end = pfy(2.6357)
    out.append(
        f'<g class="{end_cls}">'
        f'<circle cx="{px1:.1f}" cy="{y_st_end:.1f}" r="4.2" style="fill: var(--other)"/>'
        f'<text x="{px1 + 8:.1f}" y="{y_st_end - 2:.1f}" class="mono ink2" style="font-size: 11.4px; font-weight: 700">3.27 °C</text>'
        f'<circle cx="{px1:.1f}" cy="{y_ag_end:.1f}" r="5.0" style="fill: var(--blue); stroke: var(--card); stroke-width: 1.5"/>'
        f'<text x="{px1 + 8:.1f}" y="{y_ag_end + 6:.1f}" class="mono" style="font-size: 12px; font-weight: 800; fill: var(--blue)">2.64 °C</text>'
        f'<text x="{px1 + 8:.1f}" y="{y_ag_end + 21:.1f}" class="mono" style="font-size: 10.6px; font-weight: 700; fill: var(--teal)">(−19.3%)</text>'
        f"</g>"
    )

    out.append(
        f'<text x="{rx + 20}" y="{ry + rh - 14}" class="muted" style="font-size: 10.5px">'
        f"30 / 30 independent 20-yr open-DARTS replays safe (BHP 18.06–18.08 ≤ 35 MPa; Case 0062 exercises 0 / 40 restraint).</text>"
    )

    return svg_doc(
        W,
        H,
        "Case 0675 discovery: dynamic pressure-dipole rotation cuts 20-year peak producer cooling from 3.27 °C to 2.64 °C (-19.3%) inside the calibrated safety envelope",
        tl.css(),
        "\n".join(out),
    )


# ==================================================================================================
# 3. 115-Reservoir Blind Benchmark Sweep (assets/results.svg)
# ==================================================================================================

def build_results() -> str:
    W, H, T = 1160, 516, 16.0
    play = 10.2
    tl = Timeline(T, "rs")
    b115 = DATA["blind_115"]
    s = b115["summary"]
    out: list[str] = []

    out.append(
        fig_header(
            "115 Sealed Blind Reservoirs · Zero-Leakage Benchmark",
            "Paired 3-seed EMA ensembles grouped by SHA-256 geology digests (0 geological overlap)",
        )
    )

    # Top Legend Row
    out.append(
        '<line x1="26" y1="62" x2="46" y2="62" style="stroke: var(--blue); stroke-width: 3; stroke-linecap: round"/>'
        '<text x="53" y="66" style="font-size: 12px; font-weight: 750">GeoPCE (Directed Darcy + V_p)</text>'
        '<line x1="278" y1="62" x2="298" y2="62" style="stroke: var(--other); stroke-width: 2.2; stroke-linecap: round"/>'
        '<text x="305" y="66" class="ink2" style="font-size: 12px; font-weight: 600">Decoupled Base PCNO (42.77M)</text>'
        '<line x1="544" y1="62" x2="564" y2="62" style="stroke: var(--crimson); stroke-width: 1.9; stroke-dasharray: 5 3"/>'
        '<text x="571" y="66" class="muted" style="font-size: 12px">Ablated / Unprojected Variants</text>'
    )

    # Left 2x2 Diagnostic Grid (x=24..716, y=80..492)
    pw, ph = 338.0, 198.0

    # --- Panel A (Top-Left): 20-Year Blind Temperature MRE Drift ---
    ax, ay = 24.0, 80.0
    out.append(f'<rect x="{ax}" y="{ay}" width="{pw}" height="{ph}" rx="12" class="card"/>')
    out.append(f'<text x="{ax + 14}" y="{ay + 22}" style="font-size: 13.2px; font-weight: 800">a · Blind Temperature Drift (Yr 1–20)</text>')
    out.append(f'<text x="{ax + 14}" y="{ay + 38}" class="mono muted" style="font-size: 10.2px">Overall: 1.502% vs. 1.567% (−4.1%) · Cone: 3.08%</text>')

    gx0, gx1, gy0, gy1 = ax + 46, ax + pw - 54, ay + ph - 28, ay + 52
    for tv in (0.0, 1.0, 2.0, 3.0):
        ty = gy0 - (gy0 - gy1) * (tv / 3.2)
        out.append(f'<line x1="{gx0}" y1="{ty:.1f}" x2="{gx1}" y2="{ty:.1f}" style="stroke: var(--grid); stroke-width: 1"/>')
        out.append(f'<text x="{gx0 - 6}" y="{ty + 3.5:.1f}" text-anchor="end" class="mono muted" style="font-size: 9.6px">{tv:.0f}%</text>')
    for yr_t in (1, 10, 20):
        tx = gx0 + (gx1 - gx0) * (yr_t - 1) / 19.0
        out.append(f'<text x="{tx:.1f}" y="{gy0 + 16}" text-anchor="middle" class="mono muted" style="font-size: 9.6px">Yr {yr_t}</text>')

    pts_bt = [(gx0 + (gx1 - gx0) * i / 19.0, gy0 - (gy0 - gy1) * (v / 3.2)) for i, v in enumerate(b115["base_t_mre_pct"])]
    pts_gt = [(gx0 + (gx1 - gx0) * i / 19.0, gy0 - (gy0 - gy1) * (v / 3.2)) for i, v in enumerate(b115["geopce_t_mre_pct"])]
    out.append(drawn_path(tl, pts_bt, gx0, gx1, 0.4, play, "fill: none; stroke: var(--other); stroke-width: 2.1"))
    out.append(drawn_path(tl, pts_gt, gx0, gx1, 0.4, play, "fill: none; stroke: var(--blue); stroke-width: 2.7"))
    out.append(playhead(tl, gx0, gx1, gy1, gy0, 0.4, play, 0.45))
    end_a = tl.anim(hold_from(tl, play, "opacity: 1", "opacity: 0", 0.25))
    out.append(
        f'<g class="{end_a}">'
        f'<circle cx="{gx1}" cy="{pts_gt[-1][1]:.1f}" r="3.8" style="fill: var(--blue)"/>'
        f'<text x="{gx1 + 6}" y="{pts_gt[-1][1] + 9:.1f}" class="mono" style="font-size: 10.2px; font-weight: 700; fill: var(--blue)">2.85%</text>'
        f'<text x="{gx1 + 6}" y="{pts_bt[-1][1] - 4:.1f}" class="mono muted" style="font-size: 9.8px">2.95%</text>'
        f"</g>"
    )

    # --- Panel B (Top-Right): 20-Year Blind Pressure Equilibrium ---
    bx, by = 378.0, 80.0
    out.append(f'<rect x="{bx}" y="{by}" width="{pw}" height="{ph}" rx="12" class="card"/>')
    out.append(f'<text x="{bx + 14}" y="{by + 22}" style="font-size: 13.2px; font-weight: 800">b · Blind Pressure Equilibrium (Yr 1–20)</text>')
    out.append(f'<text x="{bx + 14}" y="{by + 38}" class="mono muted" style="font-size: 10.2px">0.40% P MRE · Near-well RMSE 0.137 MPa (−8.9%)</text>')

    px0, px1, py0, py1 = bx + 48, bx + pw - 54, by + ph - 28, by + 52
    for pv in (0.0, 0.4, 0.8, 1.2):
        py = py0 - (py0 - py1) * (pv / 1.25)
        out.append(f'<line x1="{px0}" y1="{py:.1f}" x2="{px1}" y2="{py:.1f}" style="stroke: var(--grid); stroke-width: 1"/>')
        out.append(f'<text x="{px0 - 6}" y="{py + 3.5:.1f}" text-anchor="end" class="mono muted" style="font-size: 9.6px">{pv:.1f}%</text>')
    for yr_t in (1, 10, 20):
        tx = px0 + (px1 - px0) * (yr_t - 1) / 19.0
        out.append(f'<text x="{tx:.1f}" y="{py0 + 16}" text-anchor="middle" class="mono muted" style="font-size: 9.6px">Yr {yr_t}</text>')

    # 3D U-Net reference line (1.06% val P MRE without global Fourier elliptic modes)
    y_unet = py0 - (py0 - py1) * (1.06 / 1.25)
    out.append(f'<line x1="{px0}" y1="{y_unet:.1f}" x2="{px1}" y2="{y_unet:.1f}" style="stroke: var(--crimson); stroke-width: 1.5; stroke-dasharray: 5 3"/>')
    out.append(f'<text x="{px0 + 6}" y="{y_unet - 5:.1f}" class="mono" style="font-size: 9.4px; font-weight: 700; fill: var(--crimson)">3D U-Net (1.06% · drops elliptic modes)</text>')

    pts_bp = [(px0 + (px1 - px0) * i / 19.0, py0 - (py0 - py1) * (v / 1.25)) for i, v in enumerate(b115["base_p_mre_pct"])]
    pts_gp = [(px0 + (px1 - px0) * i / 19.0, py0 - (py0 - py1) * (v / 1.25)) for i, v in enumerate(b115["geopce_p_mre_pct"])]
    out.append(drawn_path(tl, pts_bp, px0, px1, 0.4, play, "fill: none; stroke: var(--other); stroke-width: 1.9"))
    out.append(drawn_path(tl, pts_gp, px0, px1, 0.4, play, "fill: none; stroke: var(--blue); stroke-width: 2.7"))
    out.append(playhead(tl, px0, px1, py1, py0, 0.4, play, 0.45))
    out.append(
        f'<g class="{end_a}">'
        f'<circle cx="{px1}" cy="{pts_gp[-1][1]:.1f}" r="3.8" style="fill: var(--blue)"/>'
        f'<text x="{px1 + 6}" y="{pts_gp[-1][1] + 4:.1f}" class="mono" style="font-size: 10.2px; font-weight: 700; fill: var(--blue)">0.40%</text>'
        f"</g>"
    )

    # --- Panel C (Bottom-Left): 3D Mass & Energy PDE Conservation ---
    cx, cy = 24.0, 294.0
    out.append(f'<rect x="{cx}" y="{cy}" width="{pw}" height="{ph}" rx="12" class="card"/>')
    out.append(f'<text x="{cx + 14}" y="{cy + 22}" style="font-size: 13.2px; font-weight: 800">c · 3D Mass &amp; Energy PDE Residuals</text>')
    out.append(f'<text x="{cx + 14}" y="{cy + 38}" class="mono muted" style="font-size: 10.2px">Stop-grad P→T blocks +75% bidirectional blowup</text>')

    pde_bars = [
        ("Bidir. P↔T", "2.00e−3 (+75%)", 1.00, "--crimson"),
        ("Base PCNO", "1.43e−3 (Mass)", 0.715, "--other"),
        ("GeoPCE Mass", "1.15e−3 (−19.9%)", 0.572, "--blue"),
        ("GeoPCE Energy", "9.43e−6 (−16.1%)", 0.495, "--teal"),
    ]
    for idx, (blbl, bval, bfrac, bcol) in enumerate(pde_bars):
        ry = cy + 56 + idx * 33
        out.append(f'<text x="{cx + 14}" y="{ry + 12}" style="font-size: 10.6px; font-weight: 700">{esc(blbl)}</text>')
        track_x, track_w = cx + 114, 98.0
        out.append(f'<rect x="{track_x}" y="{ry + 2}" width="{track_w}" height="12" rx="6" style="fill: var(--faint)"/>')
        grow_c = tl.anim(
            [
                (0.0, "transform: scaleX(0)"),
                (0.6 + 0.25 * idx, "transform: scaleX(0)"),
                (2.0 + 0.25 * idx, f"transform: scaleX({bfrac:.3f})"),
                (T - 0.35, f"transform: scaleX({bfrac:.3f})"),
                (T, "transform: scaleX(0)"),
            ],
            "transform-box: fill-box; transform-origin: left center;",
        )
        out.append(f'<rect x="{track_x}" y="{ry + 2}" width="{track_w}" height="12" rx="6" class="{grow_c}" style="fill: var({bcol})"/>')
        out.append(
            f'<text x="{cx + pw - 12}" y="{ry + 12}" text-anchor="end" class="mono" '
            f'style="font-size: 9.8px; font-weight: 700; fill: var({bcol})">{esc(bval)}</text>'
        )

    # --- Panel D (Bottom-Right): Well-Rate Closure & NPV Ranking ---
    dx, dy = 378.0, 294.0
    out.append(f'<rect x="{dx}" y="{dy}" width="{pw}" height="{ph}" rx="12" class="card"/>')
    out.append(f'<text x="{dx + 14}" y="{dy + 22}" style="font-size: 13.2px; font-weight: 800">d · Well-Rate Closure &amp; NPV Ranking</text>')
    out.append(f'<text x="{dx + 14}" y="{dy + 38}" class="mono muted" style="font-size: 10.2px">Parameter-free whole-reservoir V_p projection</text>')

    # Two side-by-side comparison cards inside Panel D
    # Left: Unprojected Peaceman
    out.append(
        f'<rect x="{dx + 14}" y="{dy + 54}" width="148" height="128" rx="9" '
        f'style="fill: var(--crimson-soft); stroke: var(--crimson-rim)"/>'
        f'<text x="{dx + 24}" y="{dy + 74}" style="font-size: 11.4px; font-weight: 800; fill: var(--crimson)">Local Peaceman</text>'
        f'<text x="{dx + 24}" y="{dy + 91}" class="mono muted" style="font-size: 9.6px">~0.25 MPa ΔP noise</text>'
        f'<text x="{dx + 24}" y="{dy + 122}" class="mono" style="font-size: 21px; font-weight: 800; fill: var(--crimson)">&gt;21%</text>'
        f'<text x="{dx + 24}" y="{dy + 139}" class="ink2" style="font-size: 10.4px; font-weight: 600">surface flux error</text>'
        f'<text x="{dx + 24}" y="{dy + 166}" class="mono" style="font-size: 10px; font-weight: 700; fill: var(--crimson)">Flips 2 / 5 NPV ranks</text>'
    )
    # Right: GeoPCE V_p Closure
    vp_pulse = tl.anim(hold_from(tl, 2.2, "opacity: 1", "opacity: 0.45", 0.35))
    out.append(
        f'<g class="{vp_pulse}">'
        f'<rect x="{dx + 176}" y="{dy + 54}" width="148" height="128" rx="9" '
        f'style="fill: var(--teal-soft); stroke: var(--teal); stroke-width: 1.4"/>'
        f'<text x="{dx + 186}" y="{dy + 74}" style="font-size: 11.4px; font-weight: 800; fill: var(--teal)">GeoPCE V_p Closure</text>'
        f'<text x="{dx + 186}" y="{dy + 91}" class="mono muted" style="font-size: 9.6px">0 extra parameters</text>'
        f'<text x="{dx + 186}" y="{dy + 122}" class="mono" style="font-size: 21px; font-weight: 800; fill: var(--teal)">100%</text>'
        f'<text x="{dx + 186}" y="{dy + 139}" class="ink2" style="font-size: 10.4px; font-weight: 600">NPV rank agreement</text>'
        f'<text x="{dx + 186}" y="{dy + 166}" class="mono" style="font-size: 10px; font-weight: 700; fill: var(--teal)">0.20–0.36 kg/s err</text>'
        f"</g>"
    )

    # --- Right Flagship Scoreboard Column (x=734, w=402, y=80..492) ---
    sx, sy, sw, sh_ = 734.0, 80.0, 402.0, 412.0
    out.append(f'<rect x="{sx}" y="{sy}" width="{sw}" height="{sh_}" rx="14" class="surface"/>')
    out.append(f'<text x="{sx + 20}" y="{sy + 26}" style="font-size: 14.5px; font-weight: 800">Global Blind Summary (n = 115)</text>')
    out.append(f'<text x="{sx + 20}" y="{sy + 44}" class="muted" style="font-size: 11.4px">3-seed EMA ensemble vs. Base PCNO &amp; open-DARTS</text>')

    scoreboard = [
        ("Blind Temperature MRE", "1.50%", "−4.1% vs Base · 3.08% cone", 0.92, "--blue"),
        ("Blind Pressure MRE", "0.40%", "−8.9% near-well P RMSE", 0.94, "--blue"),
        ("3D Mass PDE Residual", "−19.9%", "0.001145 vs. 0.001430", 0.86, "--teal"),
        ("3D Energy PDE Residual", "−16.1%", "9.43e−6 vs. 1.13e−5", 0.82, "--teal"),
        ("20-Year 4D Speedup", ">1,100×", "~0.18 s GPU vs. 206 s CPU", 0.97, "--amber"),
    ]
    for i, (mtitle, mhero, msub, mfrac, mcol) in enumerate(scoreboard):
        ry = sy + 64 + i * 58
        out.append(f'<text x="{sx + 20}" y="{ry + 14}" style="font-size: 12.2px; font-weight: 750">{esc(mtitle)}</text>')
        out.append(
            f'<text x="{sx + sw - 20}" y="{ry + 14}" text-anchor="end" class="mono" '
            f'style="font-size: 14.5px; font-weight: 800; fill: var({mcol})">{esc(mhero)}</text>'
        )
        out.append(f'<rect x="{sx + 20}" y="{ry + 22}" width="{sw - 40}" height="10" rx="5" style="fill: var(--card); stroke: var(--line)"/>')
        g_cls = tl.anim(
            [
                (0.0, "transform: scaleX(0)"),
                (0.25 + 0.16 * i, "transform: scaleX(0)"),
                (1.45 + 0.16 * i, f"transform: scaleX({mfrac:.3f})"),
                (T - 0.35, f"transform: scaleX({mfrac:.3f})"),
                (T, "transform: scaleX(0)"),
            ],
            "transform-box: fill-box; transform-origin: left center;",
        )
        out.append(
            f'<rect x="{sx + 20}" y="{ry + 22}" width="{sw - 40}" height="10" rx="5" class="{g_cls}" style="fill: var({mcol})"/>'
        )
        out.append(f'<text x="{sx + 20}" y="{ry + 45}" class="mono muted" style="font-size: 10px">{esc(msub)}</text>')

    # Footer verification ledger inside scoreboard
    out.append(f'<line x1="{sx + 20}" y1="{sy + 358}" x2="{sx + sw - 20}" y2="{sy + 358}" style="stroke: var(--line-strong)"/>')
    out.append(
        f'<text x="{sx + 20}" y="{sy + 378}" class="mono ink2" style="font-size: 10.8px; font-weight: 600">'
        f"Params: 42.86M vs. 42.77M (+0.21% overhead)</text>"
    )
    out.append(
        f'<text x="{sx + 20}" y="{sy + 397}" class="mono" style="font-size: 11px; font-weight: 700; fill: var(--teal)">'
        f"✓ 30 / 30 DARTS replays safe · 23 / 23 CPU tests pass</text>"
    )

    return svg_doc(
        W,
        H,
        "115 sealed blind reservoirs benchmark: 1.50% temperature MRE, 0.40% pressure MRE, -19.9% mass PDE residual, -16.1% energy PDE residual, and >1,100x speedup",
        tl.css(),
        "\n".join(out),
    )


# ==================================================================================================
# 4. Clean Static Research Landscape & Dataset Taxonomy (assets/tasks.svg)
# ==================================================================================================

def well_glyph(cx: float, cy: float, pattern: str) -> str:
    """Miniature well-array geometry icon (blue dots = injectors, teal ring = producers)."""
    out = [f'<rect x="{cx - 18}" y="{cy - 18}" width="36" height="36" rx="6" style="fill: var(--surface); stroke: var(--line-strong)"/>']
    if pattern == "1+1":
        out.append(f'<circle cx="{cx - 8}" cy="{cy - 8}" r="3.8" style="fill: var(--blue)"/>')
        out.append(f'<circle cx="{cx + 8}" cy="{cy + 8}" r="4.4" style="fill: var(--teal)"/>')
    elif pattern == "1+4":
        out.append(f'<circle cx="{cx}" cy="{cy}" r="3.8" style="fill: var(--blue)"/>')
        for dx, dy in ((-10, -10), (10, -10), (-10, 10), (10, 10)):
            out.append(f'<circle cx="{cx + dx}" cy="{cy + dy}" r="3.6" style="fill: var(--teal)"/>')
    elif pattern == "2+2":
        for dx, dy in ((-9, -9), (9, 9)):
            out.append(f'<circle cx="{cx + dx}" cy="{cy + dy}" r="3.8" style="fill: var(--blue)"/>')
        for dx, dy in ((9, -9), (-9, 9)):
            out.append(f'<circle cx="{cx + dx}" cy="{cy + dy}" r="4.0" style="fill: var(--teal)"/>')
    elif pattern == "4+1":
        for dx, dy in ((-10, -10), (10, -10), (-10, 10), (10, 10)):
            out.append(f'<circle cx="{cx + dx}" cy="{cy + dy}" r="3.6" style="fill: var(--blue)"/>')
        out.append(f'<circle cx="{cx}" cy="{cy}" r="4.6" style="fill: var(--teal)"/>')
    return "".join(out)


def build_tasks() -> str:
    W, H = 1160, 484
    out: list[str] = []

    out.append(
        fig_header(
            "Research Landscape & Benchmark Taxonomy",
            "1,200 3D DARTS runs → SHA-256 split → 10,000 plans → 30 replays",
        )
    )
    # Legend for well markers
    out.append(
        '<circle cx="972" cy="31" r="4.2" style="fill: var(--blue)"/>'
        '<text x="982" y="35" class="mono muted" style="font-size: 10.4px">Injector</text>'
        '<circle cx="1050" cy="31" r="4.6" style="fill: var(--teal)"/>'
        '<text x="1060" y="35" class="mono muted" style="font-size: 10.4px">Producer</text>'
    )

    cx0 = 286.0  # right column start across all 4 tiers

    # --- Tier 1: 1,200 open-DARTS 3D Realizations across 4 Well Arrays (y=58, h=124) ---
    y1, h1 = 58.0, 124.0
    out.append(f'<rect x="24" y="{y1}" width="{W - 48}" height="{h1}" rx="14" class="surface"/>')
    out.append(f'<text x="40" y="{y1 + 28}" style="font-size: 15px; font-weight: 800">1 · 3D Hydrothermal Corpus</text>')
    out.append(
        f'<text x="40" y="{y1 + 49}" class="mono" style="font-size: 12.2px">'
        f'<tspan style="font-weight: 800; fill: var(--blue)">1,200</tspan>'
        f'<tspan class="ink2"> open-DARTS runs (20 yr)</tspan></text>'
    )
    out.append(f'<text x="40" y="{y1 + 69}" class="mono muted" style="font-size: 10.3px">80×80×5 grid · 1,700–3,400 m</text>')
    out.append(f'<text x="40" y="{y1 + 86}" class="mono muted" style="font-size: 10.3px">150–300 m thick · 18-ch 4D X</text>')
    out.append(f'<text x="40" y="{y1 + 104}" class="mono ink2" style="font-size: 10px">600 const · 360 dyn · 240 3-stage</text>')

    pw1, gap1 = 199.0, 11.0
    for i, pat in enumerate(DATA["taxonomy"]["patterns"]):
        px = cx0 + i * (pw1 + gap1)
        py = y1 + 14
        out.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw1}" height="96" rx="10" class="card"/>')
        out.append(well_glyph(px + 28, py + 30, pat["id"]))
        out.append(f'<text x="{px + 54:.1f}" y="{py + 25:.1f}" style="font-size: 13px; font-weight: 800">{esc(pat["name"])}</text>')
        out.append(
            f'<text x="{px + 54:.1f}" y="{py + 43:.1f}" class="mono" style="font-size: 10.8px">'
            f'<tspan style="font-weight: 700; fill: var(--blue)">{pat["total"]} runs</tspan>'
            f'<tspan class="muted"> · {pat["inj"]}I+{pat["prod"]}P</tspan></text>'
        )
        out.append(
            f'<text x="{px + 12:.1f}" y="{py + 66:.1f}" class="mono ink2" style="font-size: 9.4px">'
            f'{pat["fit"]} fit · {pat["val"]} val · {pat["blind"]} blind</text>'
        )
        out.append(f'<text x="{px + 12:.1f}" y="{py + 83:.1f}" class="muted" style="font-size: 9.6px">{esc(pat["role"])}</text>')

    # --- Tier 2: Cryptographic SHA-256 Zero-Leakage Split (y=194, h=92) ---
    y2, h2 = 194.0, 92.0
    out.append(f'<rect x="24" y="{y2}" width="{W - 48}" height="{h2}" rx="14" class="surface"/>')
    out.append(f'<text x="40" y="{y2 + 27}" style="font-size: 15px; font-weight: 800">2 · SHA-256 Geology Split</text>')
    out.append(
        f'<text x="40" y="{y2 + 47}" class="mono" style="font-size: 11.6px">'
        f'<tspan style="font-weight: 800; fill: var(--teal)">962 / 123 / 115</tspan>'
        f'<tspan class="muted"> reservoirs</tspan></text>'
    )
    out.append(f'<text x="40" y="{y2 + 66}" class="muted" style="font-size: 10.4px">Grouped by 3D k(x), φ(x) digests</text>')
    out.append(f'<text x="40" y="{y2 + 81}" class="mono ink2" style="font-size: 10px">0 geological overlap across splits</text>')

    splits = [
        ("Training · 962 (80.2%)", "3-seed EMA operator + Darcy PDE loss", "--blue", 272.0),
        ("Validation · 123 (10.2%)", "Locks +5.73 °C & +0.77 MPa buffers", "--amber", 272.0),
        ("Sealed Blind · 115 (9.6%)", "Table 1 PDE audit & unseen control sites", "--teal", 263.0),
    ]
    sx_cur = cx0
    for stitle, sdesc, scol, sw2 in splits:
        out.append(
            f'<rect x="{sx_cur:.1f}" y="{y2 + 14}" width="{sw2:.1f}" height="64" rx="10" '
            f'style="fill: var({scol}-soft); stroke: var({scol}-rim); stroke-width: 1.25"/>'
        )
        out.append(
            f'<rect x="{sx_cur + 10:.1f}" y="{y2 + 25}" width="4" height="42" rx="2" style="fill: var({scol})"/>'
            f'<text x="{sx_cur + 22:.1f}" y="{y2 + 39}" style="font-size: 12.8px; font-weight: 800; fill: var({scol})">{esc(stitle)}</text>'
            f'<text x="{sx_cur + 22:.1f}" y="{y2 + 59}" class="ink2" style="font-size: 10.8px; font-weight: 500">{esc(sdesc)}</text>'
        )
        sx_cur += sw2 + 11.0

    # --- Tier 3: 10,000-Plan Multi-Well Design Space & Regime Grid (y=298, h=86) ---
    y3, h3 = 298.0, 86.0
    out.append(f'<rect x="24" y="{y3}" width="{W - 48}" height="{h3}" rx="14" class="surface"/>')
    out.append(f'<text x="40" y="{y3 + 27}" style="font-size: 15px; font-weight: 800">3 · Design-Space Search</text>')
    out.append(
        f'<text x="40" y="{y3 + 47}" class="mono" style="font-size: 11.8px">'
        f'<tspan style="font-weight: 800; fill: var(--blue)">10,000 plans</tspan>'
        f'<tspan class="muted"> · ~0.5 GPU-h</tspan></text>'
    )
    out.append(f'<text x="40" y="{y3 + 66}" class="muted" style="font-size: 10.4px">vs. ~24 CPU-days in open-DARTS</text>')

    tier3 = [
        ("5,000 Plans · Case 0675 (4+1)", "Channeling (51.3–230 mD) · $6.37 LCOH", "--crimson", 272.0),
        ("5,000 Plans · Case 0062 (2+2)", "Tight rock · $4.30 LCOH · $24.03 LCOE", "--blue", 272.0),
        ("144-Point Regime Phase Grid", "Turnover vs. drag (22/24 DARTS match)", "--teal", 263.0),
    ]
    sx_cur = cx0
    for t3_title, t3_desc, t3_col, tw3 in tier3:
        out.append(f'<rect x="{sx_cur:.1f}" y="{y3 + 13}" width="{tw3:.1f}" height="60" rx="10" class="card"/>')
        out.append(
            f'<rect x="{sx_cur + 10:.1f}" y="{y3 + 23}" width="4" height="40" rx="2" style="fill: var({t3_col})"/>'
            f'<text x="{sx_cur + 22:.1f}" y="{y3 + 37}" style="font-size: 12.4px; font-weight: 800">{esc(t3_title)}</text>'
            f'<text x="{sx_cur + 22:.1f}" y="{y3 + 56}" class="mono muted" style="font-size: 10px">{esc(t3_desc)}</text>'
        )
        sx_cur += tw3 + 11.0

    # --- Tier 4: 30 Full-Physics Replays & Open-Science Verification (y=396, h=74) ---
    y4, h4 = 396.0, 74.0
    out.append(f'<rect x="24" y="{y4}" width="{W - 48}" height="{h4}" rx="14" class="surface"/>')
    out.append(f'<text x="40" y="{y4 + 26}" style="font-size: 15px; font-weight: 800">4 · Full-Physics Audits</text>')
    out.append(
        f'<text x="40" y="{y4 + 46}" class="mono" style="font-size: 11.8px">'
        f'<tspan style="font-weight: 800; fill: var(--teal)">30 / 30 safe</tspan>'
        f'<tspan class="muted"> · 20-yr DARTS</tspan></text>'
    )
    out.append(f'<text x="40" y="{y4 + 62}" class="mono muted" style="font-size: 10px">≤10 °C ΔT &amp; ≤35 MPa BHP</text>')

    tier4 = [
        ("30 × 20-Yr open-DARTS Replays", "Top-5 × 3 policies × 2 sites (−19.3% ΔT)", "--teal", 272.0),
        ("24 External CMG-STARS Audits", "Cross-solver Peaceman inflow stress test", "--amber", 272.0),
        ("Code Ocean Capsule (23/23 CPU)", "Offline invariant suite · MIT & CC-BY-4.0", "--blue", 263.0),
    ]
    sx_cur = cx0
    for t4_title, t4_desc, t4_col, tw4 in tier4:
        out.append(f'<rect x="{sx_cur:.1f}" y="{y4 + 10}" width="{tw4:.1f}" height="54" rx="10" class="card"/>')
        out.append(
            f'<rect x="{sx_cur + 10:.1f}" y="{y4 + 19}" width="4" height="36" rx="2" style="fill: var({t4_col})"/>'
            f'<text x="{sx_cur + 22:.1f}" y="{y4 + 33}" style="font-size: 12.4px; font-weight: 800">{esc(t4_title)}</text>'
            f'<text x="{sx_cur + 22:.1f}" y="{y4 + 50}" class="mono muted" style="font-size: 10px">{esc(t4_desc)}</text>'
        )
        sx_cur += tw4 + 11.0

    return svg_doc(
        W,
        H,
        "GeoPCE research landscape and dataset taxonomy: 1,200 open-DARTS 3D realizations across 1+1, 1+4, 2+2, and 4+1 arrays, 962/123/115 SHA-256 split, 10,000-plan design space, and 30 full-physics replays",
        "",
        "\n".join(out),
    )


# ==================================================================================================
# 5. High-Contrast Nameplate Vector Badges with Crisp Icons (assets/badge_*.svg)
# ==================================================================================================

def build_badge(left: str, right: str, right_bg: str, icon_svg: str) -> str:
    lw = int(round(text_width(left, 11.2, bold=True) + 32))
    rw = int(round(text_width(right, 11.2, bold=True) + 20))
    total = lw + rw
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total}" height="24" viewBox="0 0 {total} 24" '
        f'role="img" aria-label="{esc(left)}: {esc(right)}">\n'
        f"  <title>{esc(left)}: {esc(right)}</title>\n"
        f'  <defs>\n'
        f'    <clipPath id="r"><rect width="{total}" height="24" rx="5"/></clipPath>\n'
        f'    <linearGradient id="g" x2="0" y2="100%">\n'
        f'      <stop offset="0" stop-color="#ffffff" stop-opacity="0.08"/>\n'
        f'      <stop offset="1" stop-color="#000000" stop-opacity="0.12"/>\n'
        f"    </linearGradient>\n"
        f"  </defs>\n"
        f'  <g clip-path="url(#r)">\n'
        f'    <rect width="{lw}" height="24" fill="#1F242D"/>\n'
        f'    <rect x="{lw}" width="{rw}" height="24" fill="{right_bg}"/>\n'
        f'    <rect width="{total}" height="24" fill="url(#g)"/>\n'
        f"  </g>\n"
        f'  <g transform="translate(8, 5)">{icon_svg}</g>\n'
        f'  <g fill="#FFFFFF" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif" '
        f'font-size="11.2" font-weight="700">\n'
        f'    <text x="{24 + (lw - 24) / 2:.1f}" y="16" text-anchor="middle">{esc(left)}</text>\n'
        f'    <text x="{lw + rw / 2:.1f}" y="16" text-anchor="middle">{esc(right)}</text>\n'
        f"  </g>\n"
        f"</svg>\n"
    )


def verify_svg(name: str, text: str, require_dark_media: bool = True) -> None:
    ET.fromstring(text)
    assert "<animate" not in text.lower(), f"SMIL <animate> forbidden in {name}"
    assert "<script" not in text.lower(), f"<script> forbidden in {name}"
    if require_dark_media:
        assert "@media (prefers-color-scheme: dark)" in text, f"Missing dark theme @media in {name}"


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)

    main_svgs = {
        "logo_animated.svg": build_logo_animated(),
        "overview.svg": build_overview(),
        "discovery.svg": build_discovery(),
        "results.svg": build_results(),
        "tasks.svg": build_tasks(),
    }
    for fname, content in main_svgs.items():
        verify_svg(fname, content, require_dark_media=True)
        out_p = ASSETS / fname
        out_p.write_text(content, encoding="utf-8")
        print(f"[OK] {fname:20s} ({out_p.stat().st_size / 1024:6.1f} KB) — XML + Pure-CSS + Light/Dark verified")

    ico_journal = (
        '<path d="M2.5 1h6.5l3 3v9H2.5z" fill="none" stroke="#fff" stroke-width="1.4" stroke-linejoin="round"/>'
        '<path d="M9 1v3h3M4.8 7h4.8M4.8 10h4.8" fill="none" stroke="#fff" stroke-width="1.3" stroke-linecap="round"/>'
    )
    ico_web = (
        '<circle cx="7" cy="7" r="5.8" fill="none" stroke="#fff" stroke-width="1.35"/>'
        '<ellipse cx="7" cy="7" rx="2.6" ry="5.8" fill="none" stroke="#fff" stroke-width="1.2"/>'
        '<line x1="1.3" y1="7" x2="12.7" y2="7" stroke="#fff" stroke-width="1.2"/>'
    )
    ico_video = (
        '<rect x="1" y="2" width="12" height="10" rx="2.2" fill="none" stroke="#fff" stroke-width="1.35"/>'
        '<polygon points="5.3,4.4 9.8,7 5.3,9.6" fill="#fff"/>'
    )
    ico_hf = (
        '<ellipse cx="7" cy="3.2" rx="5.2" ry="2" fill="none" stroke="#fff" stroke-width="1.35"/>'
        '<path d="M1.8 3.2v3.8c0 1.1 2.3 2 5.2 2s5.2-.9 5.2-2V3.2" fill="none" stroke="#fff" stroke-width="1.35"/>'
        '<path d="M1.8 7v3.8c0 1.1 2.3 2 5.2 2s5.2-.9 5.2-2V7" fill="none" stroke="#fff" stroke-width="1.35"/>'
    )
    ico_capsule = (
        '<path d="M7 1L12.5 3.8v6.4L7 13 1.5 10.2V3.8z" fill="none" stroke="#fff" stroke-width="1.35" stroke-linejoin="round"/>'
        '<path d="M4.6 7.1l1.7 1.7 3.3-3.4" fill="none" stroke="#fff" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    ico_license = (
        '<circle cx="7" cy="7" r="5.7" fill="none" stroke="#fff" stroke-width="1.35"/>'
        '<path d="M8.8 5.2a2.5 2.5 0 1 0 0 3.6" fill="none" stroke="#fff" stroke-width="1.4" stroke-linecap="round"/>'
    )

    badges = {
        "badge_journal.svg": ("Journal", "Petroleum Science", "#1D4ED8", ico_journal),
        "badge_website.svg": ("Project Website", "Interactive Portal", "#0D9488", ico_web),
        "badge_video.svg": ("1080p Explainer", "Watch Film (01:52)", "#B91C1C", ico_video),
        "badge_hf.svg": ("Hugging Face", "Dataset (1,200 Runs)", "#B45309", ico_hf),
        "badge_capsule.svg": ("Code Ocean", "23/23 CPU Pass", "#15803D", ico_capsule),
        "badge_license.svg": ("License", "MIT / CC-BY-4.0", "#475569", ico_license),
    }
    for bname, (l_txt, r_txt, r_col, ico) in badges.items():
        b_svg = build_badge(l_txt, r_txt, r_col, ico)
        verify_svg(bname, b_svg, require_dark_media=False)
        (ASSETS / bname).write_text(b_svg, encoding="utf-8")
    print(f"[OK] Generated {len(badges)} high-contrast vector icon nameplate badges")


if __name__ == "__main__":
    main()
