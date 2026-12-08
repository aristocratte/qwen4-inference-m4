"""The figures of README.md and docs/results.md, drawn from the measurements in docs/results.md.

    python3 -I docs/charts/charts.py        rewrites docs/charts/*-light.png and *-dark.png

Each figure is drawn as SVG twice, with the light and the dark palette, then turned into a PNG at twice its size by
macOS's own renderer (qlmanage on a square canvas, then sips crops its middle): PNG shows everywhere, GitHub's mobile app included, and the
README picks the light or dark one with <picture>. Standard library and macOS tools only. Colors: blue for Splash
or this repo's setup, orange for llama.cpp, a pair that stays apart under every common color-vision deficiency;
every bar and dot carries its value or name, so color is never the only channel.
"""
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
PALETTES = {
    "light": dict(bg="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2", s1="#257de0",
                  s2="#f47230", good="#0aac23", later="#a3a3a3"),
    "dark": dict(bg="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747", s1="#338ced",
                 s2="#e76624", good="#0aac23", later="#6b6b6b"),
}
RENDERED = []   # (name, svg text per mode), turned into PNG at the end


def style(mode: str) -> str:
    c = PALETTES[mode]
    return (f".bg{{fill:{c['bg']}}}.ink{{fill:{c['ink']}}}.ink2{{fill:{c['ink2']}}}.grid{{stroke:{c['grid']}}}"
            f".axis{{stroke:{c['axis']}}}.s1{{fill:{c['s1']}}}.s2{{fill:{c['s2']}}}.good{{fill:{c['good']}}}"
            f".later{{fill:{c['later']}}}.line1{{stroke:{c['s1']}}}.ring{{stroke:{c['bg']}}}"
            f"text{{font-family:{FONT}}}.num{{font-variant-numeric:tabular-nums}}")


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def width_of(s: str, size: float) -> float:
    return len(str(s)) * size * 0.56   # system sans, close enough to keep labels apart


class Svg:
    def __init__(self, w: int, h: int, title: str, desc: str):
        self.w, self.h, self.parts = w, h, []
        self.head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
                     f'role="img" aria-labelledby="t d"><title id="t">{esc(title)}</title><desc id="d">{esc(desc)}</desc>'
                     '<style>{style}</style><rect class="bg" width="{w}" height="{h}" rx="8"/>')

    def text(self, x, y, s, cls="ink", size=13, anchor="start", weight=400, num=False):
        extra = " num" if num else ""
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}{extra}" font-size="{size}" '
                          f'text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>')

    def line(self, x1, y1, x2, y2, cls="grid", width=1):
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}" '
                          f'stroke-width="{width}" stroke-linecap="round"/>')

    def hbar(self, x, y, length, thick, cls):
        """A bar from x to the right, square at the baseline, 4px rounded at its end."""
        r = min(4, length / 2, thick / 2)
        self.parts.append(f'<path class="{cls}" d="M{x:.1f},{y:.1f}h{length - r:.1f}a{r},{r} 0 0 1 {r},{r}'
                          f'v{thick - 2 * r:.1f}a{r},{r} 0 0 1 -{r},{r}h-{length - r:.1f}z"/>')

    def dot(self, x, y, cls="s1", r=5):
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls} ring" stroke-width="2"/>')

    def polyline(self, points, cls="line1"):
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.parts.append(f'<polyline points="{d}" class="{cls}" fill="none" stroke-width="2" '
                          f'stroke-linejoin="round" stroke-linecap="round"/>')

    def swatch(self, x, y, cls):
        self.parts.append(f'<rect x="{x}" y="{y - 9}" width="10" height="10" rx="2" class="{cls}"/>')

    def header(self, title, subtitle):
        self.text(24, 34, title, size=16, weight=600)
        self.text(24, 54, subtitle, cls="ink2", size=12)

    def legend(self, y, items):
        x = 24
        for cls, label in items:
            self.swatch(x, y, cls)
            self.text(x + 16, y, label, cls="ink2", size=12)
            x += 16 + width_of(label, 12) + 22

    def save(self, name):
        body = self.head.replace("{w}", str(self.w)).replace("{h}", str(self.h)) + "".join(self.parts) + "</svg>\n"
        RENDERED.append((name, self.w, self.h, {m: body.replace("{style}", style(m)) for m in PALETTES}))


def engines():
    """llama.cpp against Splash: four measures, one small panel each (two scales never share an axis)."""
    panels = [("Writing at 64K context, tok/s", "25.2", "48.0"), ("Writing at 128K context, tok/s", "16.8", "44.2"),
              ("Reading an 8,000-token prompt, tok/s", "176", "439"), ("Lowest free RAM, %", "7", "26")]
    svg = Svg(760, 300, "llama.cpp against Splash on the same model files",
              "Writing at 64K: llama.cpp 25.2, Splash 48.0 tok/s. Writing at 128K: 16.8 and 44.2. Reading an "
              "8,000-token prompt: 176 and 439 tok/s. Lowest free RAM: 7 and 26 %.")
    svg.header("llama.cpp against Splash, same model files",
               "MacBook Pro M4 16 GB · UD-IQ2_XXS · overnight run, apps closed · higher is better on every panel")
    svg.legend(82, [("s2", "llama.cpp 1.1.1, tuned"), ("s1", "Splash 1.7.7")])
    for i, (label, llama, splash) in enumerate(panels):
        x0, y0 = 24 + (i % 2) * 368, 112 + (i // 2) * 106
        svg.text(x0, y0, label, cls="ink2", size=12)
        scale = 250 / max(float(llama), float(splash))
        for j, (name, shown, cls) in enumerate((("llama.cpp", llama, "s2"), ("Splash", splash, "s1"))):
            y, length = y0 + 14 + j * 28, float(shown) * scale
            svg.text(x0 + 62, y + 13, name, cls="ink2", size=12, anchor="end")
            svg.hbar(x0 + 70, y, length, 18, cls)
            svg.text(x0 + 76 + length, y + 13, shown, size=12, num=True)
        svg.line(x0 + 70, y0 + 10, x0 + 70, y0 + 70, cls="axis")
    svg.save("engines")


def tuned():
    """Every run of the rebuilt engine and of Homebrew's, to show the gain against the run-to-run noise."""
    rows = [("Splash from Homebrew", [47.4, 48.1, 48.3], "47.9"), ("Rebuilt engine", [52.1, 52.6, 52.6, 54.9], "53.0"),
            ("Rebuilt, capped at Homebrew's budget", [48.6, 49.1], "48.9")]   # means as published (from unrounded runs)
    lo, hi, x0, x1 = 44, 56, 270, 700
    svg = Svg(760, 250, "Writing speed of the rebuilt engine, one dot per run",
              "Homebrew's Splash: 47.4, 48.1, 48.3 tok/s. Rebuilt: 52.1, 52.6, 52.6, 54.9. Rebuilt capped at "
              "Homebrew's budget: 48.6, 49.1.")
    svg.header("Writing speed of the rebuilt engine, one dot per run",
               "UD-IQ2_XXS · 128K context · Claude Code open · the line marks each row's mean")
    xs = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    top = 92
    for t in range(lo, hi + 1, 2):
        svg.line(xs(t), top - 6, xs(t), top + len(rows) * 40 - 10, cls="grid")
        svg.text(xs(t), top + len(rows) * 40 + 8, t, cls="ink2", size=11, anchor="middle", num=True)
    svg.text(x1, top + len(rows) * 40 + 26, "tok/s", cls="ink2", size=11, anchor="end")
    for i, (name, runs, shown) in enumerate(rows):
        y = top + i * 40 + 12
        svg.text(x0 - 14, y + 4, name, cls="ink2", size=12, anchor="end")
        mean = sum(runs) / len(runs)
        svg.line(xs(mean), y - 11, xs(mean), y + 11, cls="axis", width=2)
        for v in runs:
            svg.dot(xs(v), y)
        svg.text(xs(max(runs)) + 12, y + 4, shown, size=12, num=True)
    svg.save("tuned-engine")


def quants():
    """Speed against distance to the full model: the cost of a closer quant, and what it did not buy."""
    points = [("UD-IQ2_XXS", 53.0, 0.194, "12.1 GB · 14/18 tasks"), ("UD-IQ2_XS", 45.15, 0.162, "13.0 GB · 13/18"),
              ("UD-Q2_K_XL", 33.6, 0.093, "16.2 GB · 13/18"), ("UD-Q3_K_XL", 25.8, 0.057, "19.4 GB · 14/18")]
    x0, x1, y0, y1 = 90, 690, 300, 96
    xs = lambda v: x0 + (v - 20) / (60 - 20) * (x1 - x0)
    ys = lambda v: y0 - v / 0.2 * (y0 - y1)
    svg = Svg(760, 360, "Writing speed against distance to the full model, per quant",
              "UD-IQ2_XXS 53.0 tok/s, KLD 0.194; UD-IQ2_XS 45.2, 0.162; UD-Q2_K_XL 33.6, 0.093; UD-Q3_K_XL 25.8, "
              "0.057. Hard code and security tasks solved: 14, 13, 13 and 14 of 18.")
    svg.header("Writing speed against distance to the full model",
               "Rebuilt Splash · 128K · KLD from Unsloth, lower is closer · tasks: 18 checked code and security tasks")
    for t in (0, 0.05, 0.1, 0.15, 0.2):
        svg.line(x0, ys(t), x1, ys(t), cls="grid")
        svg.text(x0 - 10, ys(t) + 4, f"{t:.2f}", cls="ink2", size=11, anchor="end", num=True)
    for t in range(20, 61, 10):
        svg.text(xs(t), y0 + 20, t, cls="ink2", size=11, anchor="middle", num=True)
    svg.line(x0, y0, x1, y0, cls="axis")
    svg.text(x1, y0 + 38, "writing, tok/s", cls="ink2", size=11, anchor="end")
    svg.text(x0 - 10, y1 - 14, "KLD", cls="ink2", size=11, anchor="end")
    for name, speed, kld, note in points:
        x, y = xs(speed), ys(kld)
        svg.dot(x, y)
        right = x + 12 + width_of(note, 11) < x1 + 40
        anchor, dx = ("start", 12) if right else ("end", -12)
        svg.text(x + dx, y - 2, name, size=12, anchor=anchor, weight=600)
        svg.text(x + dx, y + 13, note, cls="ink2", size=11, anchor=anchor)
    svg.save("quants")


def memory_cap():
    """The memory cap: writing speed and lowest free RAM per cap, side by side (two scales, two panels)."""
    caps = ["10 GB", "10.5 GB", "11.1 GB", "no cap"]
    speed, free = [46.6, 48.7, 47.6, 53.5], [26, 23, 19, 12]
    svg = Svg(760, 300, "Writing speed and lowest free RAM for each memory cap",
              "10 GB: 46.6 tok/s, 26 % free. 10.5 GB (default): 48.7, 23 %. 11.1 GB: 47.6, 19 %. No cap: 53 to 54, 12 %.")
    svg.header("The memory cap trades speed for free RAM",
               "Rebuilt Splash · UD-IQ2_XXS · 128K · one run per cap, Claude Code open · 10.5 GB is the default")
    panels = [("Writing, tok/s", speed, 40, 56, 4, lambda v: f"{v:g}"), ("Lowest free RAM, %", free, 0, 30, 10,
                                                                         lambda v: f"{v:g}")]
    for p, (label, values, lo, hi, step, show) in enumerate(panels):
        px0, px1, top, bottom = 60 + p * 370, 330 + p * 370, 100, 236
        ys = lambda v: bottom - (v - lo) / (hi - lo) * (bottom - top)
        xs = lambda i: px0 + 20 + i * (px1 - px0 - 40) / (len(caps) - 1)
        svg.text(px0 - 36, 84, label, cls="ink2", size=12)
        for t in range(lo, hi + 1, step):
            svg.line(px0, ys(t), px1, ys(t), cls="grid")
            svg.text(px0 - 8, ys(t) + 4, t, cls="ink2", size=11, anchor="end", num=True)
        svg.polyline([(xs(i), ys(v)) for i, v in enumerate(values)])
        for i, v in enumerate(values):
            svg.dot(xs(i), ys(v))
            svg.text(xs(i), ys(v) - 12, show(v) if i != 3 or p else "53–54", size=11, anchor="middle", num=True)
            svg.text(xs(i), bottom + 20, caps[i], cls="ink2" if i != 1 else "ink", size=11, anchor="middle",
                     weight=400 if i != 1 else 600)
    svg.save("memory-cap")


def first_token():
    """Time to the first token of a new agent session, log scale: from minutes to a tenth of a second."""
    rows = [("llama.cpp", "36,579-token prompt", 317, "5 min 17 s", "s2"),
            ("Splash, prompt not cached", "16,000-token prompt", 38.5, "38 s", "s1"),
            ("Splash, prompt cached", "same prompts, next sessions", 0.1, "0.1 s", "s1")]
    lo, hi, x0, x1 = 0.01, 1000, 250, 690
    xs = lambda v: x0 + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (x1 - x0)
    svg = Svg(760, 270, "Time to the first token of a new agent session",
              "llama.cpp: 5 min 17 s on a 36,579-token prompt. Splash without cache: 38 s on a 16,000-token prompt. "
              "Splash with its prompt cache: 0.1 s.")
    svg.header("Time to the first token of a new agent session",
               "OpenCode's first message · log scale · Splash keeps its prompt cache on the SSD, across restarts")
    svg.legend(82, [("s2", "llama.cpp 1.1.1"), ("s1", "Splash")])
    top = 108
    for t in (0.01, 0.1, 1, 10, 100, 1000):
        svg.line(xs(t), top - 6, xs(t), top + 3 * 40 - 4, cls="grid")
        svg.text(xs(t), top + 3 * 40 + 12, f"{t:g} s", cls="ink2", size=11, anchor="middle", num=True)
    for i, (name, note, v, shown, cls) in enumerate(rows):
        y = top + i * 40
        svg.text(x0 - 14, y + 8, name, size=12, anchor="end")
        svg.text(x0 - 14, y + 23, note, cls="ink2", size=11, anchor="end")
        svg.hbar(x0, y, xs(v) - x0, 18, cls)
        svg.text(xs(v) + 8, y + 14, shown, size=12, num=True)
    svg.line(x0, top - 6, x0, top + 3 * 40 - 4, cls="axis")
    svg.save("first-token")


def hero():
    """The four numbers a reader should see first, at the server's default settings."""
    tiles = [("48.7", "tok/s", "writing, 128K context"), ("396", "tok/s", "reading a prompt"),
             ("0.1", "s", "to the first token, cached prompt"), ("23", "%", "of the RAM still free")]
    svg = Svg(760, 168, "Qwen4-35B-A3B on a 16 GB Mac, at the default settings",
              "Writing 48.7 tok/s at 128K context, reading 396 tok/s, 0.1 s to the first token with a cached prompt, "
              "23 % of the RAM still free. MacBook Pro M4 16 GB, Splash tuned, 10.5 GB memory cap.")
    for i, (value, unit, label) in enumerate(tiles):
        x = 28 + i * 184
        svg.parts.append(f'<rect x="{x}" y="30" width="24" height="4" rx="2" class="s1"/>')
        svg.parts.append(f'<text x="{x}" y="84" class="ink num" font-size="40" font-weight="600">{value}'
                         f'<tspan class="ink2" font-size="16" font-weight="400" dx="6">{unit}</tspan></text>')
        svg.text(x, 110, label, cls="ink2", size=12)
    svg.text(28, 146, "Qwen4-35B-A3B, 35B parameters, 3B active per token · MacBook Pro M4, 16 GB · Splash, tuned · "
                      "10.5 GB memory cap", cls="ink2", size=12)
    svg.save("hero")


def roadmap():
    """What is done, what is being measured, what comes next."""
    lanes = [("Done", "good", [["Splash tuned: 49 tok/s at 128K"], ["One-command install,", "files pinned and checked"],
                               ["Live server view and", "memory watchdog"], ["OpenCode, pi, DeepSeek", "Harness set up"],
                               ["Agent bench: code,", "security, math"]]),
             ("Measuring", "s1", [["Looped adapter, three passes,", "on code and math"], ["GSQ-RCO IQ2_S quant,", "Mac idle"]]),
             ("Next", "later", [["Fine-tuning against the", "agent's mistakes"], ["Tool-call failures per agent"],
                                ["MTP or a longer draft", "in Splash"], ["The two constants as", "Splash options"],
                                ["Measurements from other Macs"]])]
    svg = Svg(760, 330, "Roadmap", "Done: tuned Splash at 49 tok/s, one-command install with pinned and checked files, "
              "live server view and memory watchdog, OpenCode, pi and DeepSeek Harness set up, an agent bench. "
              "Measuring: the Looped adapter on code and math, the GSQ-RCO IQ2_S quant. Next: fine-tuning, tool-call "
              "failures per agent, MTP or a longer draft, the two constants as Splash options, other Macs.")
    for i, (title, cls, items) in enumerate(lanes):
        x = 28 + i * 246
        svg.parts.append(f'<rect x="{x}" y="28" width="218" height="4" rx="2" class="{cls}"/>')
        svg.text(x, 58, title, size=15, weight=600)
        svg.text(x + width_of(title, 15) + 12, 58, str(len(items)), cls="ink2", size=13, num=True)
        y = 92
        for lines in items:
            svg.parts.append(f'<circle cx="{x + 4}" cy="{y - 4}" r="4" class="{cls}"/>')
            for j, line in enumerate(lines):
                svg.text(x + 16, y + j * 17, line, size=13)
            y += 17 * len(lines) + 16
    svg.save("roadmap")


def render():
    """SVG to PNG at twice the size: qlmanage draws a square thumbnail, sips crops it to the figure."""
    for old in HERE.glob("*.png"):
        old.unlink()
    with tempfile.TemporaryDirectory() as tmp:
        for name, w, h, bodies in RENDERED:
            for mode, body in bodies.items():
                svg = Path(tmp) / f"{name}-{mode}.svg"
                # a square canvas with the figure in its middle: qlmanage draws it at full width, sips keeps the middle
                pad = (w - h) // 2
                svg.write_text(body.replace(f'height="{h}" viewBox="0 0 {w} {h}"',
                                            f'height="{w}" viewBox="0 {-pad} {w} {w}"', 1))
                subprocess.run(["qlmanage", "-t", "-s", str(2 * w), "-o", tmp, str(svg)], capture_output=True, check=True)
                png = Path(tmp) / f"{svg.name}.png"
                subprocess.run(["sips", "-c", str(2 * h), str(2 * w), str(png), "--out", str(HERE / f"{name}-{mode}.png")],
                               capture_output=True, check=True)


if __name__ == "__main__":
    for draw in (hero, roadmap, engines, first_token, tuned, memory_cap, quants):
        draw()
    render()
    print("written:", ", ".join(sorted(p.name for p in HERE.glob("*.png"))))
