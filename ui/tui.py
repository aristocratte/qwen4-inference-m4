"""The look shared by the full-screen views (`qwen4 serve`, `qwen4 install`): colors, status pills, bars, sparklines
and big digits, on curses from the standard library. 256 colors when the terminal has them, 8 otherwise.
"""
import curses
from typing import Iterable, List, Sequence, Tuple

SPARKS = "▁▂▃▄▅▆▇█"
BIG = {   # three rows of half blocks per character
    "0": ("█▀█", "█ █", "▀▀▀"), "1": ("▀█ ", " █ ", "▀▀▀"), "2": ("▀▀█", "█▀▀", "▀▀▀"), "3": ("▀▀█", " ▀█", "▀▀▀"),
    "4": ("█ █", "▀▀█", "  ▀"), "5": ("█▀▀", "▀▀█", "▀▀▀"), "6": ("█▀▀", "█▀█", "▀▀▀"), "7": ("▀▀█", "  █", "  ▀"),
    "8": ("█▀█", "█▀█", "▀▀▀"), "9": ("█▀█", "▀▀█", "▀▀▀"), ".": (" ", " ", "▀"), "–": ("   ", "▀▀▀", "   "),
    " ": ("  ", "  ", "  "),
}


class Theme:
    """Color pairs by role. Text keeps the terminal's own colors; color goes to marks, bars and pills."""

    def __init__(self):
        rich = False
        try:
            curses.start_color()
            curses.use_default_colors()
            rich = curses.COLORS >= 256
        except curses.error:
            pass
        #            role      256-color   8-color
        roles = {"accent": (75, curses.COLOR_BLUE), "ok": (78, curses.COLOR_GREEN), "warn": (214, curses.COLOR_YELLOW),
                 "error": (203, curses.COLOR_RED), "dim": (244, curses.COLOR_WHITE), "track": (238, curses.COLOR_BLACK)}
        self.attr = {}
        for i, (role, (c256, c8)) in enumerate(roles.items(), 1):
            try:
                curses.init_pair(i, c256 if rich else c8, -1)
                curses.init_pair(i + 10, 16 if rich else curses.COLOR_BLACK, c256 if rich else c8)   # pill: dark on color
                self.attr[role], self.attr["pill_" + role] = curses.color_pair(i), curses.color_pair(i + 10)
            except curses.error:
                self.attr[role], self.attr["pill_" + role] = curses.A_BOLD, curses.A_REVERSE
        if not rich:
            self.attr["dim"] = curses.A_DIM
            self.attr["track"] = curses.A_DIM
        self.bold = curses.A_BOLD

    def __getitem__(self, role: str) -> int:
        return self.attr.get(role, 0)


def put(screen, y: int, x: int, segments: Iterable[Tuple[str, int]], right: int = 0) -> int:
    """Writes text segments from (y, x), cut at the screen's edge minus `right`. Returns the x after the last one."""
    rows, cols = screen.getmaxyx()
    if y < 0 or y >= rows:
        return x
    for text, attr in segments:
        room = cols - 1 - right - x
        if room <= 0:
            break
        text = text[:room]
        try:
            screen.addstr(y, x, text, attr)
        except curses.error:
            break
        x += len(text)
    return x


def pill(screen, y: int, x: int, text: str, theme: Theme, role: str) -> int:
    return put(screen, y, x, [(f" {text} ", theme["pill_" + role] | curses.A_BOLD)])


def bar(ratio: float, width: int) -> Tuple[str, str]:
    """The filled and empty parts of a bar, in eighths of a cell."""
    ratio = min(max(ratio, 0.0), 1.0)
    eighths = int(round(ratio * width * 8))
    full, part = divmod(eighths, 8)
    partial = "▏▎▍▌▋▊▉"[part - 1] if part else ""
    filled = "█" * full + partial
    return filled, "─" * max(0, width - len(filled))


def sparkline(values: Sequence[float], width: int) -> str:
    """The last `width` values as block heights from zero to the highest shown: a dip of a few percent stays a few
    percent high, where a scale from the lowest value would draw it as a cliff."""
    shown = [v for v in values if v is not None][-width:]
    if not shown:
        return ""
    hi = max(shown) or 1
    return "".join(SPARKS[min(7, int(max(v, 0) / hi * 7.999))] for v in shown)


def big(screen, y: int, x: int, text: str, attr: int) -> int:
    """Three rows of half-block digits; returns the x after them."""
    end = x
    for row in range(3):
        cx = x
        for ch in text:
            glyph = BIG.get(ch, BIG[" "])[row]
            put(screen, y + row, cx, [(glyph, attr)])
            cx += len(glyph) + 1
        end = cx
    return end


def big_width(text: str) -> int:
    return sum(len(BIG.get(ch, BIG[" "])[0]) + 1 for ch in text)


def columns(widths: List[int], values: Sequence[str]) -> str:
    """One table row: the first column left-aligned, the others right-aligned."""
    return "  ".join(f"{v:<{w}}" if i == 0 else f"{v:>{w}}" for i, (w, v) in enumerate(zip(widths, values)))
