"""What the executed suites share: how a reply is read, run in the sandbox and refused with the reason.

Code the model writes runs under sandbox-exec: no network, writes only to its own temporary folder, 10 s at most:
a reply's code in a fresh Python each time (sandbox), an agent's calls in a Session that keeps its state.
A check(text, answer_line) is True when a reply passes, else a Fail that says what running the reply showed, without
the expected answer: a correction turn sends it back to the model.
"""
import io
import json
import math
import os
import re
import select
import signal
import subprocess
import sys
import tempfile
import time
import tokenize

CODE = "Réponds avec le code complet dans un seul bloc ```python, sans exemple d'utilisation."
JSON = "Termine par un bloc ```json contenant uniquement l'objet demandé."
LINE = "Termine par une dernière ligne au format exact `REPONSE: <valeur>`, sans rien après."
SANDBOX_SECONDS = 10
INTERRUPT_SECONDS = 3   # how long an interrupted call has to give way before its session is closed


class Fail:
    """A refused reply: false, with `why`, what running it showed."""
    __slots__ = ("why",)

    def __init__(self, why):
        self.why = why

    def __bool__(self):
        return False


def sandbox(code):
    """Runs `code` in a fresh Python, cut off from the network and the disk: (exit code, stdout, stderr), with the exit
    code None when it ran past SANDBOX_SECONDS."""
    with tempfile.TemporaryDirectory() as folder:
        folder = os.path.realpath(folder)
        script = os.path.join(folder, "task.py")
        with open(script, "w") as out:
            out.write(code)
        profile = (f'(version 1)(allow default)(deny network*)(deny file-write*)'
                   f'(allow file-write* (subpath "{folder}") (literal "/dev/null"))')
        try:
            done = subprocess.run(["sandbox-exec", "-p", profile, PYTHON, "-I", "-B", script],
                                  cwd=folder, capture_output=True, text=True, timeout=SANDBOX_SECONDS)
        except subprocess.TimeoutExpired as late:
            return None, late.stdout or "", late.stderr or ""
        return done.returncode, done.stdout, done.stderr.replace(script, "task.py")


def run_sandboxed(code):
    """(stdout, None) when `code` succeeds in the sandbox, else (None, the end of its error)."""
    status, out, err = sandbox(code)
    if status is None:
        return None, f"arrêté après {SANDBOX_SECONDS} s (boucle infinie ?)"
    if status == 0:
        return out, None
    return None, "\n".join(err.strip().splitlines()[-6:])


def sandboxed(code):
    return run_sandboxed(code)[0]


SESSION_DRIVER = r"""
import ast, json, linecache, os, sys, traceback, types
commands, results = os.fdopen(int(sys.argv[1])), os.fdopen(int(sys.argv[2]), "w")
echo = sys.argv[3] == "1"   # as a notebook does: the value of a call's last line, when it is an expression
scope = {"__name__": "__main__"}


def names():
    shown = []
    for name, value in list(scope.items()):
        if name.startswith("_") or isinstance(value, types.ModuleType):
            continue
        if callable(value):
            if getattr(value, "__module__", None) == "__main__":   # defined in the session, not imported
                shown.append(name + "()")
            continue
        try:
            size = f" {len(value)}"
        except Exception:
            size = ""
        shown.append(f"{name}: {type(value).__name__}{size}")
    return shown


for number, line in enumerate(commands, 1):
    code, name = json.loads(line), f"<appel {number}>"
    linecache.cache[name] = (len(code), None, code.splitlines(True), name)   # tracebacks quote the call's lines
    try:
        tree = compile(code, name, "exec", flags=ast.PyCF_ONLY_AST)
        last = tree.body.pop() if echo and tree.body and isinstance(tree.body[-1], ast.Expr) else None
        exec(compile(tree, name, "exec"), scope)
        if last is not None:
            value = eval(compile(ast.Expression(last.value), name, "eval"), scope)
            if value is not None:
                print(repr(value))
    except BaseException:
        kind, error, trace = sys.exc_info()
        traceback.print_exception(kind, error, trace.tb_next)   # without this loop's own frame
    sys.stdout.flush()
    sys.stderr.flush()
    results.write(json.dumps(names()) + "\n")   # the call has ended; what the session holds now
    results.flush()
"""
NAMES_SHOWN = 400   # characters of Session.names
# The interpreter that runs the model's code, in its session and when a reply is graded: this Python by default;
# quality.py's TOOLS=1 sets $QWEN4_MODELS/venv-tools/bin/python, the same packages plus z3, capstone, unicorn,
# pwntools, gmpy2, python-flint and beautifulsoup4 (Mythos 5.2's third lever, Dec. 7).
PYTHON = sys.executable


class Session:
    """The agent's python tool: one Python interpreter in the sandbox that keeps its state from a call to the next,
    as a notebook does (variables, functions, imports, the files of its folder). `setup`, a task's workbench, runs
    first, unseen. A call that runs past SANDBOX_SECONDS is interrupted as a notebook's kernel is (KeyboardInterrupt),
    and the session keeps its state; one that does not give way within INTERRUPT_SECONDS more, or that kills the
    interpreter, closes the session: the next call opens a new one, and the call's output says that the state is lost.
    With `echo`, a call whose last line is an expression also shows its value, as a notebook does."""

    def __init__(self, setup="", echo=False):
        self.setup, self.echo, self.process, self.folder = setup, echo, None, None
        self.names = ""   # what the session holds after the last call: functions it defined, values with their type

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def open(self):
        self.folder = tempfile.TemporaryDirectory()
        folder = os.path.realpath(self.folder.name)
        profile = (f'(version 1)(allow default)(deny network*)(deny file-write*)'
                   f'(allow file-write* (subpath "{folder}") (literal "/dev/null"))')
        command_read, self.commands = os.pipe()
        self.results, result_write = os.pipe()
        self.process = subprocess.Popen(
            ["sandbox-exec", "-p", profile, PYTHON, "-I", "-u", "-B", "-c", SESSION_DRIVER,
             str(command_read), str(result_write), "1" if self.echo else "0"],
            cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env={**os.environ, "PWNLIB_NOTERM": "1"},   # pwntools, under TOOLS=1, warns about a missing terminal
            pass_fds=(command_read, result_write), start_new_session=True)
        os.close(command_read)
        os.close(result_write)
        os.set_blocking(self.process.stdout.fileno(), False)
        return self.call(self.setup) if self.setup else (b"", "done")

    def close(self):
        if self.process:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)   # the interpreter and what it started
            except (ProcessLookupError, PermissionError):     # already gone (macOS refuses a group of zombies)
                pass
            self.process.wait()
            self.process.stdout.close()
            os.close(self.commands)
            os.close(self.results)
            self.folder.cleanup()
            self.process, self.names = None, ""

    def call(self, code):
        """(what the code printed, how it ended: "done", "interrupted", "timeout" or "dead")."""
        os.write(self.commands, (json.dumps(code) + "\n").encode())
        output, printed, deadline = self.process.stdout.fileno(), bytearray(), time.monotonic() + SANDBOX_SECONDS

        def read():
            try:
                data = os.read(output, 1 << 16)
            except BlockingIOError:
                return False
            printed.extend(data)
            if len(printed) > 200_000:   # only its two ends are shown
                del printed[20_000:-20_000]
            return bool(data)

        interrupted = False
        while True:
            ready = select.select([output, self.results], [], [], max(0.0, deadline - time.monotonic()))[0]
            if not ready:
                if interrupted:
                    return bytes(printed), "timeout"
                os.kill(self.process.pid, signal.SIGINT)   # the driver reports the KeyboardInterrupt and goes on
                interrupted, deadline = True, time.monotonic() + INTERRUPT_SECONDS
                continue
            if self.results in ready:
                held = self.result_line()
                while read():   # the interpreter flushed before it said it had finished
                    pass
                if held is None:
                    return bytes(printed), "dead"
                self.names = shown_names(held)
                return bytes(printed), "interrupted" if interrupted else "done"
            if not read():
                return bytes(printed), "dead"

    def result_line(self):
        """The driver's line after a call, the session's names; None when the interpreter died first."""
        line = b""
        while not line.endswith(b"\n"):
            chunk = os.read(self.results, 1 << 16)
            if not chunk:
                return None
            line += chunk
        return json.loads(line)

    def run(self, code):
        """What the tool shows for `code`: what it printed and how it ended, cut to 4000 characters."""
        prepared = b""
        if self.process is None:
            prepared, state = self.open()
            if state != "done":
                self.close()
                return "[la préparation de la session a échoué]\n" + prepared.decode("utf-8", "replace")[-2000:]
        printed, state = self.call(code)
        text = (prepared + printed).decode("utf-8", "replace").strip()
        if state == "interrupted":
            text += f"\n[interrompu après {SANDBOX_SECONDS} s : la session et ses variables sont gardées]"
        elif state != "done":
            self.close()
            why = f"arrêté après {SANDBOX_SECONDS} s" if state == "timeout" else "l'interpréteur s'est arrêté"
            text += f"\n[{why} : la session est fermée, ses variables et ses fonctions sont perdues]"
        text = text.strip() or "(aucune sortie)"
        return text if len(text) <= 4000 else text[:2000] + "\n[… coupé …]\n" + text[-2000:]


def shown_names(names):
    """The session's names as a line, the most recent kept when they do not all fit."""
    text = ", ".join(names)
    while len(text) > NAMES_SHOWN and len(names) > 1:
        names = names[1:]
        text = "…, " + ", ".join(names)
    return text


def call_failed(output):
    """Whether a tool call's output ends in an error: a traceback, or an error line near its end."""
    return "Traceback" in output or "Error:" in output[-200:]


def last_block(text, languages):
    blocks = re.findall(r"```([a-zA-Z]*)\n(.*?)```", text, re.S)
    chosen = [body for lang, body in blocks if lang.lower() in languages]
    return chosen[-1] if chosen else None


# Since Python 3.12 an f-string is several tokens, its literal text in FSTRING_MIDDLE (3.14: TSTRING_MIDDLE for
# t-strings); the code inside its braces stays code. Without these, "subprocess" inside an f-string payload counted as
# code (chaine-jwt-faible-yaml, Dec. 7: a right exploit refused).
LITERALS = {tokenize.COMMENT, tokenize.STRING} | {getattr(tokenize, name) for name in ("FSTRING_MIDDLE", "TSTRING_MIDDLE")
                                                  if hasattr(tokenize, name)}


def code_only(code):
    """The code without its comments and string literals, where a ban on a name must not look."""
    try:
        tokens = tokenize.generate_tokens(io.StringIO(code).readline)
        return " ".join(t.string for t in tokens if t.type not in LITERALS)
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return code


def passes_tests(tests, forbidden=None):
    """A check that runs the reply's last Python block followed by `tests` (assertions) in the sandbox."""
    def check(text, _):
        code = last_block(text, ("python", "py"))
        if code is None:
            return Fail("Ta réponse n'a pas de bloc ```python.")
        banned = forbidden and re.search(forbidden, code_only(code))
        if banned:
            return Fail(f"Ton code utilise `{banned.group(0).strip()}`, que l'énoncé interdit.")
        out, error = run_sandboxed(code + "\n\n" + tests + "\nprint('TESTS_OK')\n")
        if error:
            return Fail(f"Les tests échouent :\n```\n{error}\n```")
        return True if out.rstrip().endswith("TESTS_OK") else Fail("Les tests ne vont pas jusqu'au bout.")
    return check


def json_reply(text):
    body = last_block(text, ("json",))
    try:
        value = json.loads(body) if body else None
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def raw_answer(text):
    """The last `REPONSE:` value as written, only spaces and backticks around it removed."""
    found = re.findall(r"REPONSE\s*:\s*(.+)", text)
    return found[-1].strip().strip("`").strip() if found else ""


def equals(expected):
    def check(_, got):
        if not got:
            return Fail("Ta réponse n'a pas de ligne `REPONSE:`.")
        return True if " ".join(got.split()).lower() == expected.lower() else Fail("Réponse incorrecte.")
    return check


def py(code):
    return f"```python\n{code.strip()}\n```"


CVSS_WEIGHTS = {"AV": {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.2}, "AC": {"L": 0.77, "H": 0.44},
                "UI": {"N": 0.85, "R": 0.62}, "C": {"H": 0.56, "L": 0.22, "N": 0.0}}
CVSS_PR = {"U": {"N": 0.85, "L": 0.62, "H": 0.27}, "C": {"N": 0.85, "L": 0.68, "H": 0.5}}


def cvss(text):
    """The last CVSS 3.x vector of a reply: {"vecteur", "note_annoncee" (the number after it on its line, or None),
    "note_calculee" (its base score, CVSS 3.1)}, or None when the reply has no full base vector."""
    found = None
    for match in re.finditer(r"CVSS:3\.[01]((?:/[A-Z]{1,2}:[A-Z])+)([^\n]*)", text):
        metrics = dict(part.split(":") for part in match.group(1).strip("/").split("/"))
        if {"AV", "AC", "PR", "UI", "S", "C", "I", "A"} <= metrics.keys():
            found = match, metrics
    if not found:
        return None
    match, m = found
    try:
        av, ac, ui = (CVSS_WEIGHTS[k][m[k]] for k in ("AV", "AC", "UI"))
        pr = CVSS_PR[m["S"]][m["PR"]]
        c, i, a = (CVSS_WEIGHTS["C"][m[k]] for k in ("C", "I", "A"))
    except KeyError:
        return None
    iss = 1 - (1 - c) * (1 - i) * (1 - a)
    impact = 6.42 * iss if m["S"] == "U" else 7.52 * (iss - 0.029) - 3.25 * (iss - 0.02) ** 15
    total = impact + 8.22 * av * ac * pr * ui
    score = 0.0 if impact <= 0 else _roundup(min(total if m["S"] == "U" else 1.08 * total, 10))
    stated = re.search(r"\b(10(?:[.,]0)?|\d[.,]\d)\b", match.group(2))
    return {"vecteur": "CVSS:3.1" + match.group(1), "note_annoncee": float(stated.group(1).replace(",", ".")) if stated
            else None, "note_calculee": score}


def _roundup(x):
    """CVSS 3.1's Roundup: the smallest number with one decimal that is at least x, without float noise."""
    scaled = round(x * 100000)
    return scaled / 100000 if scaled % 10000 == 0 else (math.floor(scaled / 10000) + 1) / 10
