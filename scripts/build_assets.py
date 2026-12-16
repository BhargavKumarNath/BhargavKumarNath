# /// script
# requires-python = ">=3.12"
# dependencies = ["fonttools"]
# ///
"""Build the profile README artwork (light and dark) as self-contained SVGs.

Usage: uv run scripts/build_assets.py [path/to/website]

Fonts come from the portfolio repo. GitHub does not load web fonts inside SVGs,
so all text is converted to vector paths.
"""

import sys
from pathlib import Path
from xml.sax.saxutils import escape

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SITE = Path(sys.argv[1] if len(sys.argv) > 1 else "~/dev/web/website").expanduser()
FONTS = SITE / "node_modules/geist/dist/fonts/geist-sans"

# One palette for everything: the ink, paper and brass of the original header.
THEMES = {
    "dark": {
        "bg": "#101010",
        "line": "#35352f",
        "fg": "#e1e0cc",
        "muted": "#a7a79b",
        "dim": "#2c2c27",
        "accent": "#c9a876",
        "add": "#7fbf7a",
        "rem": "#e07a6c",
    },
    "light": {
        "bg": "#f6f5ef",
        "line": "#d9d8cb",
        "fg": "#24251f",
        "muted": "#65665a",
        "dim": "#e3e2d5",
        "accent": "#94743f",
        "add": "#3d7a39",
        "rem": "#b4453a",
    },
}
LANG = {"Python": "#3572A5", "Rust": "#dea584", "CUDA": "#76b900"}
STILL = "@media(prefers-reduced-motion:reduce){*{animation:none!important}}"


class Face:
    """A font that renders strings as SVG path data."""

    def __init__(self, name: str, family: str = "geist-sans", prefix: str = "Geist") -> None:
        font = TTFont(FONTS.parent / family / f"{prefix}-{name}.ttf")
        self.upm = font["head"].unitsPerEm
        self.cmap = font.getBestCmap()
        self.glyphs = font.getGlyphSet()

    def width(self, text: str, size: float) -> float:
        return sum(self.glyphs[self.cmap[ord(c)]].width for c in text) * size / self.upm

    def draw(self, x, y, text, size, fill, anchor="start", track=0.0) -> str:
        x -= {"start": 0, "middle": 0.5, "end": 1}[anchor] * self.width(text, size)
        scale = size / self.upm
        out = []
        for ch in text:
            glyph = self.glyphs[self.cmap[ord(ch)]]
            pen = SVGPathPen(self.glyphs)
            glyph.draw(pen)
            if d := pen.getCommands():
                out.append(f'<path transform="translate({x:.1f} {y}) scale({scale:.5f} {-scale:.5f})" d="{d}"/>')
            x += glyph.width * scale + track
        return f'<g fill="{fill}">{"".join(out)}</g>'

    def wrap(self, text: str, size: float, limit: float) -> list[str]:
        lines = [""]
        for word in text.split():
            trial = f"{lines[-1]} {word}".strip()
            if self.width(trial, size) <= limit:
                lines[-1] = trial
            else:
                lines.append(word)
        return lines


REG, MED, SEMI, BOLD = Face("Regular"), Face("Medium"), Face("SemiBold"), Face("Bold")
MONO = Face("Regular", "geist-mono", "GeistMono")


def write(name, theme, w, h, body, alt, css=""):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="{escape(alt)}"><title>{escape(alt)}</title><style>{css}{STILL}</style>{body}</svg>\n'
    )
    (ASSETS / f"{name}-{theme}.svg").write_text(svg)


# ---------------------------------------------------------------- header


def build_header(theme):
    c = THEMES[theme]
    a, line = c["accent"], c["line"]
    ticks = "".join(
        f'<path d="M0 -{134 if i % 5 == 0 else 138}V-142" transform="rotate({i * 6})" '
        f'stroke="{a if i % 5 == 0 else line}" stroke-width="{1.6 if i % 5 == 0 else 1}"/>'
        for i in range(60)
    )
    mech = (
        f'<g transform="translate(995 180)" fill="none">{ticks}'
        f'<g stroke="{line}"><circle r="119"/><circle r="88"/><circle r="48"/>'
        f'<path d="M-126 0H126M0-126V126M-89-89L89 89M-89 89L89-89"/></g>'
        f'<g class="cw"><path d="M0-119A119 119 0 0 1 119 0" stroke="{a}" stroke-width="3"/>'
        f'<circle cx="119" r="4" fill="{a}"/></g>'
        f'<g class="ccw"><path d="M-88 0A88 88 0 0 0 0 88" stroke="{a}" stroke-width="2"/>'
        f'<circle cy="88" r="5" fill="{c["bg"]}" stroke="{a}" stroke-width="2"/></g>'
        f'<g class="gear"><circle r="30" stroke="{a}" stroke-width="7" stroke-dasharray="5.5 6.28"/></g>'
        f'<g class="hand"><path d="M0 14V-112" stroke="{a}" stroke-width="2"/><circle cy="-112" r="3.5" fill="{a}"/></g>'
        f'<circle r="8" fill="{c["bg"]}" stroke="{a}" stroke-width="2"/></g>'
    )
    css = (
        ".cw{animation:spin 24s linear infinite}.ccw{animation:spin 16s linear infinite reverse}"
        ".gear{animation:spin 12s linear infinite}.hand{animation:spin 60s steps(60) infinite}"
        "@keyframes spin{to{transform:rotate(360deg)}}"
    )
    body = (
        f'<rect width="1200" height="360" rx="16" fill="{c["bg"]}"/>'
        f'<path class="rule" d="M48 46H100V49H48Z" fill="{a}"/>'
        + MONO.draw(115, 52, "PRECISION MECHANISM", 14, c["muted"], track=3)
        + f'<g class="p1">{BOLD.draw(46, 134, "Bhargav Kumar Nath", 60, c["fg"], track=-1.4)}</g>'
        + f'<g class="p2">{REG.draw(49, 178, "Data Scientist / Machine Learning Engineer", 23, c["muted"])}</g>'
        + f'<g class="p3">{MED.draw(48, 256, "Patterns first.", 32, c["fg"])}'
        + f"{MED.draw(48, 296, 'Precision always.', 32, a)}</g>"
        + mech
    )
    write(
        "header",
        theme,
        1200,
        360,
        body,
        "Bhargav Kumar Nath, Data Scientist and Machine Learning Engineer. Patterns first. Precision always.",
        css,
    )


# ---------------------------------------------------------------- merged pull requests, as a git graph

PULLS = [
    (
        "gbench",
        "google-deepmind/gbench #71",
        "GPU cluster scripts run on macOS, and failed deploys stop billing",
        "Dec 2026",
        73,
        10,
    ),
    ("tract", "sonos/tract #3848", "Closed a memory-safety hole in a Rust scratch buffer", "Dec 2026", 23, 13),
    (
        "coreai-models",
        "apple/coreai-models #524",
        "Top-p and min-p sampling without sorting 262,144 logits",
        "Nov 2026",
        387,
        11,
    ),
    ("memray", "bloomberg/memray #1056", "CSV export keeps each thread's allocations separate", "Oct 2026", 64, 2),
    (
        "coreai-optimization",
        "apple/coreai-optimization #71",
        "Fixed shared-weight quantization-aware training",
        "Aug 2026",
        115,
        19,
    ),
]
ROW = 68


def build_pulls(theme):
    c = THEMES[theme]
    a = c["accent"]
    for i, (slug, repo, title, date, add, rem) in enumerate(PULLS):
        top = 34 if i == 0 else 0
        bottom = 34 if i == len(PULLS) - 1 else ROW
        branch = "M16 66C16 52 44 54 44 40V28C44 14 16 16 16 2"
        css = (
            f".s{{animation:flow 2.4s {i * 0.24:.2f}s linear infinite}}@keyframes flow{{0%{{transform:translateY({ROW}px);opacity:1}}"
            "20%{transform:translateY(0);opacity:1}21%,100%{opacity:0}}"
        )
        minus = f"−{rem}"
        body = (
            f'<path d="M16 {top}V{bottom}" stroke="{c["line"]}" stroke-width="2"/>'
            f'<circle class="s" cx="16" r="2.5" fill="{a}" opacity="0"/>'
            f'<path class="b" pathLength="100" d="{branch}" fill="none" stroke="{a}" stroke-width="2"/>'
            f'<circle cx="44" cy="34" r="6.5" fill="{c["bg"]}" stroke="{a}" stroke-width="2.5"/>'
            f'<circle cx="16" cy="3" r="3.5" fill="{a}"/>'
            f'<g class="t"><rect x="66" y="5" width="657" height="58" rx="9" fill="{c["bg"]}" stroke="{c["line"]}"/>'
            + MED.draw(82, 29, title, 15.5, c["fg"])
            + MONO.draw(82, 50, repo, 11.5, c["muted"])
            + REG.draw(708, 50, date, 12, c["muted"], "end")
            + MED.draw(708, 29, minus, 13, c["rem"], "end")
            + MED.draw(708 - MED.width(minus, 13) - 8, 29, f"+{add}", 13, c["add"], "end")
            + "</g>"
        )
        assert 82 + MED.width(title, 15.5) < 600, title
        write(f"pr-{slug}", theme, 724, ROW, body, f"{repo}, merged {date}: {title}", css)


# ---------------------------------------------------------------- projects

W = 360
MOTION = ".hot{animation:pulse 2.4s ease-in-out infinite}@keyframes pulse{50%{opacity:.45}}"


def paragraph(text, y, size, fill):
    lines = REG.wrap(text, size, W - 40)
    assert len(lines) <= 2, text
    return "".join(REG.draw(20, y + 18 * i, t, size, fill) for i, t in enumerate(lines))


def footer(c, langs: list[str], extra: str) -> str:
    x, out = 20, [f'<path d="M20 224H340" stroke="{c["line"]}"/>']
    for lang in langs:
        out.append(f'<circle cx="{x + 5}" cy="246" r="5" fill="{LANG[lang]}"/>')
        out.append(REG.draw(x + 16, 251, lang, 13, c["muted"]))
        x += 30 + REG.width(lang, 13)
    out.append(REG.draw(340, 251, extra, 13, c["muted"], "end"))
    return "".join(out)


def build_projects(theme: str) -> None:
    c = THEMES[theme]

    def card(slug, title, summary, figure, langs, extra, alt):
        body = (
            SEMI.draw(20, 37, title, 19, c["fg"])
            + paragraph(summary, 62, 13.5, c["muted"])
            + figure
            + footer(c, langs, extra)
        )
        frame = f'<rect x=".5" y=".5" width="{W - 1}" height="267" rx="10" fill="{c["bg"]}" stroke="{c["line"]}"/>'
        write(slug, theme, W, 268, frame + body, alt, MOTION)

    bar = lambda x, y, w, fill, h=14: f'<rect class="g" x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}"/>'

    fig = (
        MED.draw(20, 120, "Failed payments recovered", 13, c["fg"])
        + bar(20, 134, 320 * 0.611, c["accent"])
        + SEMI.draw(20 + 320 * 0.611 + 10, 147, "61.1%", 15, c["fg"])
        + bar(20, 158, 320 * 0.546, c["dim"])
        + REG.draw(20 + 320 * 0.546 + 10, 170, "54.6% fixed", 13, c["muted"])
        + REG.draw(20, 206, "Pricing is unproven and stays in shadow mode", 12.5, c["muted"])
    )
    card(
        "praxis",
        "Praxis",
        "A daily pricing and payment-retry loop that knows when not to act.",
        fig,
        ["Python"],
        "Runs daily on Cloud Run",
        "Praxis recovers 61.1% of failed payments against 54.6% for a fixed schedule.",
    )

    fig = "".join(
        f'<rect class="{"hot" if i == 11 else "f"}" style="animation-delay:{0 if i == 11 else i * 0.08:.2f}s" x="{20 + i % 6 * 54}" y="{112 + i // 6 * 32}" width="50" height="26" rx="4" fill="{c["accent"] if i == 11 else c["dim"]}"/>'
        for i in range(12)
    ) + MED.draw(20, 206, "1 of 12 projections caused all 8 flips", 13, c["fg"])
    card(
        "systolic-drift",
        "SystolicDrift",
        "What low-precision arithmetic does to a language model's predictions.",
        fig,
        ["Python"],
        "SmolLM2-135M",
        "SystolicDrift: 1 of 12 projections caused all 8 prediction flips in SmolLM2-135M.",
    )

    squares = lambda y, n, fill: "".join(
        f'<rect class="f" style="animation-delay:{i * 0.012:.2f}s" x="{20 + i % 32 * 7.2:.1f}" y="{y + i // 32 * 8}" width="5.4" height="6" rx="1" fill="{fill}"/>'
        for i in range(n)
    )
    fig = (
        squares(116, 15, c["muted"])
        + REG.draw(340, 123, "15 static", 13, c["muted"], "end")
        + squares(136, 128, c["accent"])
        + SEMI.draw(340, 158, "128 paged", 15, c["fg"], "end")
        + MED.draw(20, 190, "Sequences in the same 302 MB", 13, c["fg"])
        + REG.draw(20, 209, "Best case. Decoding is 21% slower.", 12.5, c["muted"])
    )
    card(
        "pageforge",
        "PageForge",
        "A paged KV-cache with logits bit-identical to Hugging Face.",
        fig,
        ["Rust", "CUDA"],
        "RTX 4070",
        "PageForge holds 128 sequences where static allocation holds 15, a best case. Decoding is 21% slower.",
    )

    fig = (
        MED.draw(20, 120, "Llama-3-8B-shaped block latency", 13, c["fg"])
        + bar(20, 134, 230, c["dim"])
        + REG.draw(260, 146, "eager", 13, c["muted"])
        + bar(20, 158, 230 / 1.28, c["accent"])
        + SEMI.draw(20 + 230 / 1.28 + 10, 171, "1.28x faster", 15, c["fg"])
        + REG.draw(20, 206, "Median of 8 runs. Some other kernels lose.", 12.5, c["muted"])
    )
    card(
        "cuda-kernels",
        "Custom CUDA Kernels",
        "12 hand-written kernels for LLM workloads, called from PyTorch.",
        fig,
        ["Rust", "CUDA"],
        "RTX 4070",
        "Custom CUDA Kernels: a Llama-3-8B-shaped block runs 1.28x faster, median of 8 runs.",
    )


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    for theme in THEMES:
        build_header(theme)
        build_pulls(theme)
        build_projects(theme)
    print(len(list(ASSETS.glob("*.svg"))), "files written")
