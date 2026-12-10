"""What the Splash server started by `qwen4 serve` is doing: a full-screen view in a terminal, plain lines otherwise.

    python3 -I view.py --pid PID --log LOG --samples SAMPLES [--port 8091] [--title TEXT]

It reads Splash's log as it grows (loading, requests, memory waits), Splash's /status (the request in progress) and
the samples memguard.sh writes (free RAM, pressure, swap). It returns when the engine exits (0), when q is pressed
(10: the caller stops the server) or on Ctrl-C (130). UI=lines: one line an event and, in a terminal, one status line.
"""
from __future__ import annotations

import argparse
import curses
import dataclasses
import json
import locale
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ui"))
import tui  # noqa: E402

QUIT = 10
TIME = re.compile(r"(\d\d:\d\d:\d\d) (.*)")
WAITED = 5   # seconds a memory claim may wait before it is worth a warning (restoring the weights takes ~1 s)
RUNNING, DONE, CANCELLED = "running", "done", "cancelled"
CLIENTS = "OpenCode: opencode · pi: qwen4 pi · DeepSeek Harness: qwen4 dsh"


def group(n) -> str:
    return f"{int(n):,}"


def num(text: str) -> int:
    match = re.search(r"\d[\d,]*", text or "")
    return int(match.group().replace(",", "")) if match else 0


def first(pattern: str, text: str, default: float = 0.0) -> float:
    match = re.search(pattern, text)
    return float(match.group(1)) if match else default


@dataclasses.dataclass
class Request:
    id: str
    at: str
    prompt: int = 0
    cached: int = 0
    effort: str = ""
    output: Optional[int] = None
    read: Optional[int] = None      # tok/s reading the prompt, when it was long enough to say
    write: Optional[float] = None   # tok/s writing
    wait: Optional[float] = None    # seconds to the first token
    state: str = RUNNING


@dataclasses.dataclass
class Event:
    at: str
    text: str
    tone: str = ""                  # "", ok, warn, error
    request: bool = False           # a request starting or ending: the full screen shows those in its table


class Meter:
    """Tokens per second of one counter over the last `window` seconds. Splash moves its counters in steps (a prompt
    advances one unit of rows at a time), so the rate runs from one step to the next, not to each poll: polls between
    two steps would draw a sawtooth. A counter that stops for a whole window falls toward zero."""

    def __init__(self, window: float):
        self.window, self.key, self.samples = window, None, []

    def add(self, key, count: int, now: float) -> Optional[float]:
        if key != self.key:
            self.key, self.samples = key, [(now, count)]
            return None
        if count != self.samples[-1][1]:
            self.samples.append((now, count))
        while len(self.samples) > 2 and now - self.samples[1][0] >= self.window:
            self.samples.pop(0)
        then, before = self.samples[0]
        end, last = self.samples[-1] if now - self.samples[-1][0] < self.window else (now, count)
        return (last - before) / (end - then) if end > then else None


class Memory:
    """Free RAM (%), pressure level (1 normal, 2 high, 4 critical) and swap (MB): memguard's last sample, or measured
    here every few seconds when there is none (GUARD=off)."""

    def __init__(self, samples: str):
        self.samples, self.measured, self.last = samples, 0.0, (100, 1, 0)

    def now(self):
        try:
            with open(self.samples, "rb") as file:
                file.seek(max(0, os.fstat(file.fileno()).st_size - 256))
                line = file.read().strip().split(b"\n")[-1].decode()
            at, level, free, swap = line.split("\t")[:4]
            if time.time() - int(at) < 5:
                return int(free), int(level), int(swap)
        except (OSError, ValueError, IndexError):
            pass
        if time.time() - self.measured >= 3:
            self.measured = time.time()
            swap = re.search(r"used = ([\d.]+)([MG])", run("sysctl", "-n", "vm.swapusage"))
            self.last = (int(first(r"free percentage: (\d+)", run("memory_pressure"), 100)),
                         int(first(r"(\d+)", run("sysctl", "-n", "kern.memorystatus_vm_pressure_level"), 1)),
                         int(float(swap.group(1)) * (1024 if swap.group(2) == "G" else 1)) if swap else 0)
        return self.last


def run(*command) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


class Watch:
    """The server as its log, /status and memguard's samples describe it."""

    def __init__(self, args):
        self.args = args
        self.memory = Memory(args.samples)
        self.offset, self.rest = 0, b""
        self.requests: Dict[str, Request] = {}
        self.events: List[Event] = []
        self.started, self.ready_at, self.checked, self.status_at = time.time(), None, 0.0, 0.0
        self.loading = ""
        self.read: Optional[int] = None      # the last speeds measured, tok/s
        self.write: Optional[float] = None
        self.live = ""                       # the speed being measured right now: read or write
        self.doing = ""                      # the request in progress, in words
        self.progress: Optional[float] = None   # share of the prompt read, while reading one
        self.asleep = False                  # Splash released the weights after 30 min without a request
        self.pending: Optional[float] = None
        self.warned = False
        self.reader, self.writer = Meter(10), Meter(5)
        self.write_hist: List[float] = []   # live speeds, one a second, for the sparklines
        self.thermal = "nominal"            # macOS's thermal state, as Splash reports it: fair and above slow the GPU
        self.experts_gb: Optional[float] = None   # routed experts held in memory
        self.expert_hit: Optional[float] = None   # share of the experts a written token needs found in memory
        self.ssd_rate: Optional[float] = None     # GB/s of weights read from the SSD since the last sample
        self.disk_sample: Optional[tuple] = None
        self.read_hist: List[float] = []

    def event(self, at, text, tone="", request=False):
        self.events.append(Event(at, text, tone, request))

    def current(self) -> Optional[Request]:
        return next((r for r in reversed(list(self.requests.values())) if r.state == RUNNING), None)

    def poll_log(self):
        try:
            with open(self.args.log, "rb") as log:
                log.seek(self.offset)
                data = log.read()
        except OSError:
            return
        self.offset += len(data)
        *lines, self.rest = (self.rest + data).split(b"\n")
        for line in lines:
            text = line.decode("utf-8", "replace").rstrip("\r")
            match = TIME.fullmatch(text)
            at, text = match.groups() if match else (time.strftime("%H:%M:%S"), text)
            self.line(at, text)

    def line(self, at: str, line: str):
        parts = line.split(" · ")
        head = parts[0]

        def field(prefix):
            return next((p[len(prefix):] for p in parts[1:] if p.startswith(prefix)), "")

        r = None
        if head in ("Started", "Done", "Cancelled") and len(parts) > 1:
            rid = parts[1][len("request "):] if parts[1].startswith("request ") else parts[1]
            r = self.requests.setdefault(rid, Request(rid, at))
            r.prompt, r.cached = num(field("input ")) or r.prompt, num(field("cached ")) or r.cached
        if r and head == "Started":
            effort = field("effort ").split(" ")[-1]
            r.effort = "default" if effort in ("", "absent") else effort
            self.event(at, f"request {r.id}: {group(r.prompt)} tokens, {group(r.cached)} cached · reasoning {r.effort}",
                       request=True)
        elif r and head == "Done":
            r.output, r.wait = num(field("output ")), first(r"([\d.]+)", field("TTFT "))
            speed = next((p for p in parts if p.endswith(" tok/s")), None)
            r.write = float(speed.split()[0]) if speed else None
            fresh = r.prompt - r.cached
            r.read = int(fresh / r.wait) if fresh >= 512 and r.wait > 0 else None   # a short prompt says nothing
            r.state = DONE
            self.read, self.write = r.read or self.read, r.write or self.write
            speeds = (f" · reading {group(r.read)} tok/s" if r.read else "") + \
                     (f" · writing {r.write:.1f} tok/s" if r.write else "")
            self.event(at, f"request {r.id} done: {group(r.output)} tokens{speeds} · first token after {r.wait:.1f} s",
                       request=True)
        elif r and head == "Cancelled":
            r.output, r.state = num(field("output ")), CANCELLED
            self.event(at, f"request {r.id} cancelled by the client after {group(r.output)} tokens", "warn", True)
        elif head == "Error" and "streams/lookup" not in line:
            self.event(at, "error: " + line.split(" · ", 1)[-1], "error")
        elif head.startswith("Memory:"):
            if ": pending" in line:
                self.pending = self.pending or time.time()
            elif re.search(r"\bmet\b|cleared|growth available", line):
                self.pending, self.warned = None, False
        elif head.startswith("Weights released"):
            self.asleep = True
            minutes = int(first(r"after (\d+)", line)) // 60
            self.event(at, f"weights released after {minutes} min without a request")
        elif head == "Ready":
            self.event(at, "model ready", "ok")
        elif head.startswith("Loading"):
            self.loading = "reading the model"
        elif head.startswith("Weights loaded"):
            self.loading = "weights loaded"
        elif head.startswith("Warming up") and len(parts) > 1:
            step = re.match(r"(\d+) of (\d+)", parts[1])
            self.loading = f"warming up {step.group(1)} of {step.group(2)}" if step else "warming up"

    def fetch(self, path: str):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.args.port}{path}", timeout=1) as answer:
                return answer.status, answer.read()
        except (OSError, ValueError):
            return None, b""

    def splash_status(self, now: float):
        code, body = self.fetch("/status")
        try:
            status = json.loads(body) if code == 200 else {}
        except ValueError:
            status = {}
        self.asleep = bool((status.get("weights") or {}).get("released")) or (self.asleep and not status)
        self.read_engine(status, now)
        active = (status.get("active_requests") or [None])[0]
        self.doing, self.progress, self.live = "", None, ""
        if not active:
            return
        rid, phase = active.get("id"), active.get("phase")
        if phase == "prefill":
            total, done = active.get("prompt_tokens") or 0, active.get("prompt_processed") or 0
            rate = self.reader.add(f"{rid}-read", done, now)
            rate = int(rate) if rate else None
            self.read, self.live = rate or self.read, "read"
            if rate:
                self.read_hist = (self.read_hist + [rate])[-300:]
            self.progress = done / total if total else 0
            left = f" · {int((total - done) / rate)} s left" if rate else ""
            self.doing = f"request {rid} · prompt {group(done)} / {group(total)}{left}"
        elif phase == "decode":
            generated = active.get("generated_tokens") or 0
            rate = self.writer.add(f"{rid}-write", generated, now)
            self.write, self.live = rate or self.write, "write"
            if rate:
                self.write_hist = (self.write_hist + [rate])[-300:]
            self.doing = f"request {rid} · answer {group(generated)} tokens"
        elif phase == "waiting_resources":
            self.doing = f"request {rid} · waiting for memory"
        else:
            self.doing = f"request {rid} · " + {"queued": "queued"}.get(phase, str(phase))

    def read_engine(self, status: dict, now: float):
        """Why the speed moves: thermal state, experts in memory and found there, SSD reads."""
        if not status:
            return
        self.thermal = status.get("thermal_state") or self.thermal
        accounts = {a.get("name"): a.get("current_bytes", 0) for a in (status.get("memory_governor") or {}).get("accounts", [])}
        if "experts" in accounts:
            self.experts_gb = accounts["experts"] / 1e9
        hit = ((status.get("streamed_experts") or {}).get("decode") or {}).get("hit_rate")
        self.expert_hit = hit if hit else self.expert_hit
        read = (status.get("disk") or {}).get("weights_read_bytes")
        if read is not None:
            if self.disk_sample and now > self.disk_sample[0]:
                self.ssd_rate = max(0.0, read - self.disk_sample[1]) / (now - self.disk_sample[0]) / 1e9
            self.disk_sample = (now, read)

    def refresh(self):
        now = time.time()
        self.poll_log()
        if self.pending and now - self.pending > WAITED and not self.warned:
            self.warned = True
            self.event(time.strftime("%H:%M:%S"), "Splash is waiting for memory: close some apps, "
                                                  "or restart with MAX_MEMORY=9G", "warn")
        if self.ready_at is None and now - self.checked >= 1:
            self.checked = now
            if self.fetch("/ready")[0] == 200:   # /health answers before the weights are loaded
                self.ready_at = now
        busy = self.current() is not None
        if not busy:   # the log said the request ended: /status is read only every 5 s from now on
            self.doing, self.progress, self.live = "", None, ""
        if self.ready_at and now - self.status_at >= (1 if busy else 5):
            self.status_at = now
            self.splash_status(now)

    def alive(self) -> bool:
        try:
            os.kill(self.args.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        state = run("ps", "-o", "stat=", "-p", str(self.args.pid)).strip()
        return bool(state) and not state.startswith("Z")   # bash reaps the engine only after this returns


def level_word(level: int) -> str:
    return {1: "normal", 2: "high"}.get(level, "critical")


def swap_text(mb: int) -> str:
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{mb} MB"


# --- full screen ---------------------------------------------------------------------------------

COLUMNS = (("Time", 8), ("Req", 4), ("Prompt", 8), ("Cached", 8), ("Answer", 7), ("Read/s", 7), ("Write/s", 7),
           ("1st token", 9))


def table_row(r: Request):
    def maybe(value, show):
        return show(value) if value is not None else "…" if r.state == RUNNING else "–"

    write = "cancel" if r.state == CANCELLED else maybe(r.write, lambda w: f"{w:.1f}")
    return (r.at, r.id, group(r.prompt) if r.prompt else "–", group(r.cached) if r.prompt else "–",
            maybe(r.output, group), maybe(r.read, group), write, maybe(r.wait, lambda s: f"{s:.1f} s"))


def duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{int(seconds)} s" if minutes == 0 else f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d}"


def stat(screen, theme, y, x, width, label, value, unit, history, live, tone="accent"):
    """A label, the value in big digits, its unit, and a sparkline of its history under it."""
    tui.put(screen, y, x, [(label, theme["dim"])])
    attr = (theme[tone] if live else 0) | curses.A_BOLD
    end = tui.big(screen, y + 1, x, value, attr)
    tui.put(screen, y + 3, end, [(unit, theme["dim"])])
    spark = tui.sparkline(history, width - 2)
    tui.put(screen, y + 5, x, [(spark, theme[tone])] if spark else [("waiting for data", theme["dim"])])


def full_screen(screen, watch: Watch) -> int:
    theme = tui.Theme()
    try:
        curses.curs_set(0)
    except curses.error:
        pass
    screen.timeout(250)
    tones = {"ok": theme["ok"], "warn": theme["warn"], "error": theme["error"], "": 0}
    widths = [w for _, w in COLUMNS]
    ticked = 0.0
    while True:
        now = time.time()
        if now - ticked >= 1:
            ticked = now
            watch.refresh()
            if not watch.alive():
                return 0
        if screen.getch() in (ord("q"), ord("Q")):
            return QUIT

        rows, cols = screen.getmaxyx()
        screen.erase()
        x0 = 2
        # top line: name, settings, uptime
        x = tui.pill(screen, 0, x0, "Qwen4", theme, "accent")
        tui.put(screen, 0, x + 2, [(watch.args.title, theme["dim"])])
        up = f"up {duration(now - watch.started)}"
        tui.put(screen, 0, max(x0, cols - len(up) - 3), [(up, theme["dim"])])

        # status line
        if watch.ready_at is None:
            x = tui.pill(screen, 2, x0, "LOADING", theme, "warn")
            tui.put(screen, 2, x + 2, [(f"{int(now - watch.started)} s", 0), (f"  {watch.loading}", theme["dim"])])
        else:
            busy = watch.current() is not None
            x = tui.pill(screen, 2, x0, "SERVING" if busy else "READY", theme, "accent" if busy else "ok")
            x = tui.put(screen, 2, x + 2, [(f"http://127.0.0.1:{watch.args.port}", curses.A_BOLD)])
            if watch.thermal not in ("nominal", "", None):
                hot = watch.thermal in ("serious", "critical")
                x = tui.pill(screen, 2, x + 2, "HOT" if hot else "WARM", theme, "error" if hot else "warn")
                x = tui.put(screen, 2, x + 1, [(f"thermal {watch.thermal}: the GPU slows down", theme["dim"])])
            if watch.asleep:
                tui.put(screen, 2, x + 2, [("weights asleep, reloaded by the next request", theme["dim"])])
        done = [r for r in watch.requests.values() if r.state != RUNNING]
        written = sum(r.output or 0 for r in done)
        summary = f"{len(done)} request{'' if len(done) == 1 else 's'} · {group(written)} tokens written"
        tui.put(screen, 2, max(x0, cols - len(summary) - 3), [(summary, theme["dim"])])

        # the three numbers
        free, level, swap = watch.memory.now()
        y = 4
        if cols >= 96:
            w = (cols - 4) // 3
            stat(screen, theme, y, x0, w, "Writing", f"{watch.write:.1f}" if watch.write else "–", "tok/s",
                 watch.write_hist, watch.live == "write")
            stat(screen, theme, y, x0 + w, w, "Reading", f"{watch.read}" if watch.read else "–", "tok/s",
                 watch.read_hist, watch.live == "read")
            mx = x0 + 2 * w
            tone = "ok" if level == 1 else "warn" if level == 2 else "error"
            tui.put(screen, y, mx, [("Memory", theme["dim"])])
            end = tui.big(screen, y + 1, mx, str(free), curses.A_BOLD)
            tui.put(screen, y + 3, end, [("% free", theme["dim"])])
            filled, empty = tui.bar((100 - free) / 100, w - 4)
            tui.put(screen, y + 5, mx, [(filled, theme[tone]), (empty, theme["track"])])
            tui.put(screen, y + 6, mx, [(f"pressure {level_word(level)}", theme[tone]),
                                         (f"  ·  swap {swap_text(swap)}", theme["dim"])])
            engine = []
            if watch.experts_gb is not None:
                engine.append(f"experts {watch.experts_gb:.1f} GB in memory")
            if watch.expert_hit is not None:
                engine.append(f"{watch.expert_hit:.1%} found")
            if watch.ssd_rate is not None:
                engine.append(f"SSD {watch.ssd_rate:.1f} GB/s")
            tui.put(screen, y + 7, mx, [("  ·  ".join(engine), theme["dim"])])
            y += 9
        else:   # narrow: one line each
            tui.put(screen, y, x0, [("Writing ", theme["dim"]), (f"{watch.write:.1f} tok/s" if watch.write else "–",
                                                               curses.A_BOLD), ("   Reading ", theme["dim"]),
                                     (f"{watch.read} tok/s" if watch.read else "–", curses.A_BOLD)])
            tui.put(screen, y + 1, x0, [("Memory  ", theme["dim"]), (f"{free} % free", curses.A_BOLD),
                                         (f"  pressure {level_word(level)}  swap {swap_text(swap)}", theme["dim"])])
            y += 3

        # the request in progress
        if watch.doing:
            phase = {"read": ("READING", "accent"), "write": ("WRITING", "accent")}.get(watch.live, ("WAITING", "warn"))
            x = tui.pill(screen, y, x0, phase[0], theme, phase[1])
            tui.put(screen, y, x + 2, [(watch.doing, curses.A_BOLD)])
            if watch.progress is not None:
                filled, empty = tui.bar(watch.progress, cols - 14)
                tui.put(screen, y + 1, x0, [(filled, theme["accent"]), (empty, theme["track"]),
                                             (f" {watch.progress:4.0%}", theme["dim"])])
        elif watch.ready_at:
            tui.put(screen, y, x0, [("No request. ", theme["dim"]), (CLIENTS, theme["dim"])])
        y += 3

        # recent requests and the log share what is left
        notes = [e for e in watch.events if not e.request][-4:]
        bottom = rows - 2 - (len(notes) + 2 if notes else 0)
        requests = list(watch.requests.values())[::-1]
        if requests and y < bottom:
            tui.put(screen, y, x0, [(tui.columns(widths, [n for n, _ in COLUMNS]), theme["dim"])])
            for yy, r in zip(range(y + 1, bottom), requests):
                tui.put(screen, yy, x0, [(tui.columns(widths, table_row(r)), curses.A_BOLD if r.state == RUNNING else 0)])
        if notes:
            tui.put(screen, bottom + 1, x0, [("Log", theme["dim"])])
            for yy, e in zip(range(bottom + 2, rows - 1), notes):
                tui.put(screen, yy, x0, [(e.at + "  ", theme["dim"]), (e.text, tones[e.tone])])
        tui.put(screen, rows - 1, x0, [("q", curses.A_BOLD), (" stop the server", theme["dim"])])
        screen.refresh()


# --- plain lines ---------------------------------------------------------------------------------

def lines(watch: Watch, terminal: bool) -> int:
    clear = "\r\033[K" if terminal else ""
    bold, dimmed, end = ("\033[1m", "\033[2m", "\033[0m") if terminal else ("", "", "")
    colors = {"ok": "\033[32m", "warn": "\033[33m", "error": "\033[31m"} if terminal else {}
    shown, announced = 0, False
    while watch.alive():
        watch.refresh()
        for e in watch.events[shown:]:
            color = colors.get(e.tone, "")
            print(f"{clear}{color}{e.at}  {e.text}{end if color else ''}", flush=True)
        shown = len(watch.events)
        if watch.ready_at and not announced:
            announced = True
            print(f"{clear}Ready in {int(watch.ready_at - watch.started)} s: http://127.0.0.1:{watch.args.port}"
                  f"{dimmed} (Ctrl-C stops it){end}\n  {dimmed}{CLIENTS}{end}", flush=True)
        if terminal:
            free, level, swap = watch.memory.now()
            memory = f"{free} % RAM free" + ("" if level == 1 else f" · pressure {level_word(level)}")
            if watch.ready_at is None:
                text = f"{int(time.time() - watch.started)} s · {watch.loading or 'loading'}"
            else:
                read = f"reading {group(watch.read)} tok/s" if watch.read else "reading –"
                write = f"writing {watch.write:.1f} tok/s" if watch.write else "writing –"
                read = bold + read + end if watch.live == "read" else read
                write = bold + write + end if watch.live == "write" else write
                text = f"{watch.doing or dimmed + 'idle' + end} · {read} · {write}"
            print(f"{clear}  {text} · {memory}", end="", flush=True)
        time.sleep(1)
    print(clear, end="", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pid", type=int, required=True, help="the engine's process")
    parser.add_argument("--log", required=True)
    parser.add_argument("--samples", required=True, help="memguard.sh's samples")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--title", default="")
    watch = Watch(parser.parse_args())
    terminal = sys.stdout.isatty() and os.environ.get("TERM", "dumb") != "dumb"
    try:
        if terminal and os.environ.get("UI", "") != "lines":
            locale.setlocale(locale.LC_ALL, "")
            if locale.getpreferredencoding(False).upper().replace("-", "") != "UTF8":   # the bar needs UTF-8
                locale.setlocale(locale.LC_ALL, "en_US.UTF-8")
            return curses.wrapper(full_screen, watch)
        return lines(watch, terminal)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
