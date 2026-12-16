"""Render a year of GitHub contributions as an animated 3D skyline (light and dark SVG).

Usage: GH_TOKEN=... python3 scripts/build_skyline.py <login> <out_dir>

Standard library only, so it runs on a bare GitHub Actions runner. The motion is a
diagonal wavefront, the order in which data moves through a systolic array.
"""

import json
import os
import sys
import urllib.request
from datetime import date
from pathlib import Path

QUERY = """query($login: String!) {
  user(login: $login) { contributionsCollection { contributionCalendar {
    totalContributions weeks { contributionDays { date contributionCount contributionLevel weekday } }
  } } }
}"""

LEVELS = ["NONE", "FIRST_QUARTILE", "SECOND_QUARTILE", "THIRD_QUARTILE", "FOURTH_QUARTILE"]
# Same ink, paper and brass as the rest of the profile.
THEMES = {
    "dark": {
        "bg": "#101010", "line": "#35352f", "fg": "#e1e0cc", "muted": "#a7a79b", "glint": "#fff3d6",
        "ramp": ["#25251f", "#5b4c31", "#8a7146", "#b8975f", "#e6c88e"],
    },
    "light": {
        "bg": "#f6f5ef", "line": "#d9d8cb", "fg": "#24251f", "muted": "#65665a", "glint": "#ffffff",
        "ramp": ["#e6e5d9", "#d9c59c", "#bd9f66", "#94743f", "#654d24"],
    },
}  # fmt: skip

W, H = 724, 362
WEEK = (11.8, 2.8)  # screen step per week: right and slightly down
DAY = (-10.2, 7.8)  # screen step per weekday: left and down, toward the viewer
ORIGIN = (76.0, 134.0)
GAP = 0.86  # fraction of a cell covered by its block
CYCLE, STEP = 8.0, 0.075  # seconds per wave, and between neighbouring diagonals
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"


def fetch(login: str) -> dict:
    request = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": QUERY, "variables": {"login": login}}).encode(),
        headers={"Authorization": f"bearer {os.environ['GH_TOKEN']}", "User-Agent": "profile-skyline"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if "errors" in payload:
        raise RuntimeError(payload["errors"])
    return payload["data"]["user"]["contributionsCollection"]["contributionCalendar"]


def shade(colour: str, factor: float) -> str:
    return "#" + "".join(f"{round(int(colour[i : i + 2], 16) * factor):02x}" for i in (1, 3, 5))


def streaks(counts: list[int]) -> tuple[int, int]:
    longest = run = 0
    for count in counts:
        run = run + 1 if count else 0
        longest = max(longest, run)
    # Today may not have a contribution yet, which should not break the current streak.
    tail = counts if counts[-1] else counts[:-1]
    current = 0
    for count in reversed(tail):
        if not count:
            break
        current += 1
    return longest, current


def points(*pairs) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pairs)


def render(calendar: dict, theme: str) -> str:
    c = THEMES[theme]
    weeks = [w["contributionDays"] for w in calendar["weeks"]]
    days = [d for week in weeks for d in week]
    counts = [d["contributionCount"] for d in days]
    peak = max(days, key=lambda d: d["contributionCount"])
    top_count = max(peak["contributionCount"], 1)
    longest, current = streaks(counts)

    blocks, beacon, months, seen = [], "", [], None
    # Weeks then weekdays ascending draws back to front, so nearer towers cover farther ones.
    for w, week in enumerate(weeks):
        first = date.fromisoformat(week[0]["date"])
        if first.month != seen and first.day <= 7:
            seen = first.month
            x = ORIGIN[0] + w * WEEK[0] + 7.4 * DAY[0]
            y = ORIGIN[1] + w * WEEK[1] + 7.4 * DAY[1] + 8
            months.append(f'<text x="{x:.0f}" y="{y:.0f}" font-size="10" fill="{c["muted"]}">{first:%b}</text>')
        for day in week:
            d, count = day["weekday"], day["contributionCount"]
            colour = c["ramp"][LEVELS.index(day["contributionLevel"])]
            rise = 3 + (count / top_count) ** 0.5 * 86 if count else 3
            x = ORIGIN[0] + w * WEEK[0] + d * DAY[0]
            y = ORIGIN[1] + w * WEEK[1] + d * DAY[1]
            a = (x, y - rise)
            b = (a[0] + WEEK[0] * GAP, a[1] + WEEK[1] * GAP)
            e = (a[0] + DAY[0] * GAP, a[1] + DAY[1] * GAP)
            f = (b[0] + DAY[0] * GAP, b[1] + DAY[1] * GAP)
            be, ee, fe = ((px, py + rise) for px, py in (b, e, f))  # base corners
            top = points(a, b, f, e)
            delay = (w + d) * STEP - CYCLE  # negative: the wave is already running on load
            blocks.append(
                f'<g class="c" style="animation-delay:{delay:.2f}s">'
                f'<polygon points="{points(e, f, fe, ee)}" fill="{shade(colour, 0.72)}"/>'
                f'<polygon points="{points(b, f, fe, be)}" fill="{shade(colour, 0.52)}"/>'
                f'<polygon points="{top}" fill="{colour}"/>'
                f'<polygon class="s" style="animation-delay:{delay:.2f}s" points="{top}" fill="{c["glint"]}" opacity="0"/>'
                "</g>"
            )
            if day is peak and count:
                cx, cy = (a[0] + f[0]) / 2, (a[1] + f[1]) / 2
                when = date.fromisoformat(day["date"])
                beacon = (
                    f'<path d="M{cx:.1f} {cy - 4:.1f}V{cy - 34:.1f}" stroke="{c["ramp"][4]}" stroke-width="1"/>'
                    f'<circle class="b" cx="{cx:.1f}" cy="{cy - 36:.1f}" r="3" fill="{c["ramp"][4]}"/>'
                    f'<text x="{cx:.1f}" y="{cy - 45:.1f}" font-size="11" text-anchor="middle" fill="{c["fg"]}">'
                    f"{count} on {when.day} {when:%b}</text>"
                )

    def stat(x, y, value, label, anchor="start", size=22):
        return (
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="600" text-anchor="{anchor}" fill="{c["fg"]}">'
            f'{value}</text><text x="{x}" y="{y + 17}" font-size="11.5" text-anchor="{anchor}" fill="{c["muted"]}">'
            f"{label}</text>"
        )

    total = calendar["totalContributions"]
    stats = (
        stat(24, 46, f"{total:,}", "contributions in the last year", size=34)
        + stat(700, 40, f"{longest} days", "longest streak", "end")
        + stat(580, 40, f"{current} days", "current streak", "end")
    )
    css = (
        f".c{{animation:lift {CYCLE}s ease-in-out infinite}}.s{{animation:glint {CYCLE}s ease-in-out infinite}}"
        "@keyframes lift{0%,12%,100%{transform:translateY(0)}6%{transform:translateY(-9px)}}"
        "@keyframes glint{0%,12%,100%{opacity:0}6%{opacity:.6}}"
        ".b{animation:beat 2s ease-in-out infinite}@keyframes beat{50%{opacity:.25}}"
        "@media(prefers-reduced-motion:reduce){*{animation:none!important}}"
    )
    label = f"{total:,} contributions in the last year, shown as a 3D skyline. Longest streak {longest} days."
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="{FONT}" role="img" aria-label="{label}"><title>{label}</title><style>{css}</style>'
        f'<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="10" fill="{c["bg"]}" stroke="{c["line"]}"/>'
        f"{''.join(months)}{''.join(blocks)}{beacon}{stats}</svg>\n"
    )


if __name__ == "__main__":
    login, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    calendar = fetch(login)
    for theme in THEMES:
        (out / f"skyline-{theme}.svg").write_text(render(calendar, theme))
    print(f"{calendar['totalContributions']} contributions rendered to {out}")
