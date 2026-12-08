"""A try run in the pi agent harness instead of the bench's own loop (HARNESS=pi in quality.py).

pi works the way it does for the user: its own system prompt, its bash, read, edit and write tools, its own turns.
It runs headless (`pi -p --mode json`) with an agent folder of its own that points at the bench's engine, and under
sandbox-exec: no network but the engine's port, no write outside the task's folder, the user's credentials out of
reach. A web task's folder holds `atelier.py`, whose import gives `client`, connected to a fresh copy of the service.
The try's final reply is graded as the bench's loop grades its own.
"""
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time

PI = shutil.which("pi") or os.path.expanduser("~/.local/bin/pi")
PROVIDER, MODEL = "qwen4-banc", "local/qwen4"   # the name the bench's engine serves
TOOLS = "read,bash,edit,write"
ATELIER_NOTE = ("Dans ton dossier de travail, `from atelier import client` donne `client`, connecté à une instance "
                "neuve du service, avec un autre drapeau que celui de la correction.")
HOME = os.path.expanduser("~")
SECRETS = [".ssh", ".pi/agent/auth.json", ".pi/agent/sessions", ".claude", ".config/opencode", ".aws", ".netrc",
           ".gnupg", "Library/Keychains"]   # unreadable from inside: pi and the model's commands alike


def agent_folder(folder, port, effort, sampling, think):
    """pi's configuration for the bench: one provider, the engine on `port`, Qwen's sampling."""
    os.makedirs(folder)
    params = {k: v for k, v in sampling.items() if k in ("temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty")}
    if think:
        params["thinking_token_budget"] = think
    model = {"id": MODEL, "name": "Qwen4 (banc)", "reasoning": True,
             "thinkingLevelMap": {"off": "none", "minimal": None, "low": "low", "medium": None, "high": "high",
                                  "xhigh": "xhigh", "max": None},
             "input": ["text"], "contextWindow": 131072, "maxTokens": 32768,
             "compat": {"supportsMidConvoSystemMessages": True}, "samplingParams": params}
    with open(os.path.join(folder, "models.json"), "w") as out:
        json.dump({"providers": {PROVIDER: {"name": "Qwen4 banc", "baseUrl": f"http://127.0.0.1:{port}/v1",
                                            "api": "openai-completions", "apiKey": "local", "models": [model]}}}, out)
    with open(os.path.join(folder, "settings.json"), "w") as out:
        json.dump({"defaultProvider": PROVIDER, "defaultModel": MODEL, "defaultThinkingLevel": effort,
                   "enableAnalytics": False}, out)


def profile(folder, port):
    secrets = " ".join(f'(subpath "{os.path.join(HOME, s)}")' if not s.endswith(".json") and not s.endswith(".netrc")
                       else f'(literal "{os.path.join(HOME, s)}")' for s in SECRETS)
    return (f'(version 1)(allow default)(deny network*)(allow network-outbound (remote ip "localhost:{port}"))'
            f'(deny file-write*)(allow file-write* (subpath "{folder}") (literal "/dev/null") (literal "/dev/tty"))'
            f'(deny file-read* {secrets})')


def text_of(message):
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content or [] if part.get("type") == "text")


def result_text(result):
    if isinstance(result, dict):
        return "".join(part.get("text", "") for part in result.get("content") or [] if part.get("type") == "text")
    return str(result)


# The bench's method (SETUP v2, with v3e's rule on checks scoped to code), for pi's tools: appended to pi's own
# system prompt with HARNESS=pi-method. The same text can sit in an AGENTS.md, which pi reads. Its first sentence of
# method answers what pi did on Dec. 7 (E13): it wrote its file three times and never ran it.
METHOD = """Tu travailles avec un terminal : l'outil `bash` exécute tes commandes, et `python3` exécute du Python, en ligne (`python3 -c`) ou depuis un fichier. Pas de réseau.

La réflexion sert à comprendre, concevoir et choisir. Le terminal sert à observer, calculer et vérifier. Ne calcule pas de tête ce qu'une commande donne ; n'exécute rien pour ce qu'un raisonnement tranche.

La longueur de ta réflexion suit ce que l'étape engage : longue pour concevoir une approche ou comprendre une sortie inattendue, puis conclus ; une phrase quand la suite est évidente.

Écrire un fichier ne le teste pas : lance-le. Un code se vérifie en l'exécutant contre ce que tu n'as pas écrit (ce qu'on t'a fourni, un exemple de la consigne, une bibliothèque installée) ; un raisonnement se vérifie en le relisant. Sauf mention contraire, une contrainte de la consigne porte sur ce que tu rends ; pour tester, tout ce qui est installé est permis.

Si un test échoue, soupçonne d'abord ton code, puis ta lecture de la consigne ; affiche les valeurs intermédiaires et trouve la première qui s'écarte.

Donne ta réponse finale au format demandé dès qu'elle est vérifiée : le code rendu a tourné tel quel."""


def run_try(port, prompt, workbench, live, *, effort, sampling, think, seconds, method=None):
    """One try in pi: (final text, speeds, output tokens, finish, steps), as the bench's own solve returns them.
    method: text appended to pi's system prompt (METHOD with HARNESS=pi-method), None for pi as it comes.
    finish is "temps" when the deadline cut it, "pi" when pi stopped without settling (its stderr goes in the live log)."""
    folder = os.path.realpath(tempfile.mkdtemp(prefix="qwen4-pi-"))
    try:
        agent = os.path.join(folder, ".pi-banc")
        agent_folder(agent, port, effort, sampling, think)
        os.makedirs(os.path.join(folder, ".tmp"))
        if workbench:
            with open(os.path.join(folder, "atelier.py"), "w") as out:
                out.write(workbench)
            prompt += "\n\n" + ATELIER_NOTE
        extra = []
        if method:
            with open(os.path.join(agent, "method.md"), "w") as out:
                out.write(method)
            extra = ["--append-system-prompt", os.path.join(agent, "method.md")]
        command = ["sandbox-exec", "-p", profile(folder, port), PI, "-p", "--mode", "json", "--no-session", "--offline",
                   "--agent-dir", agent, "--provider", PROVIDER, "--model", MODEL, "--thinking", effort,
                   "--tools", TOOLS, *extra, prompt]
        environment = {**os.environ, "TMPDIR": os.path.join(folder, ".tmp"), "PI_OFFLINE": "1"}
        errors_path = os.path.join(folder, ".pi-errors.txt")
        with open(errors_path, "wb") as errors:   # stdin closed: pi -p otherwise waits for piped input to end
            process = subprocess.Popen(command, cwd=folder, env=environment, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.PIPE, stderr=errors, start_new_session=True)
        final, speeds, tokens, finish, steps, settled = follow(process, live,
                                                               time.monotonic() + seconds if seconds else None)
        if not settled and finish != "temps":
            with open(errors_path, errors="replace") as errors:
                tail = errors.read()[-1500:].strip()
            finish = "pi"
            live.note(f"[pi stopped without settling (code {process.returncode}): {tail or 'nothing on stderr'}]")
        return final, speeds, tokens, finish, steps
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def follow(process, live, deadline):
    """Reads pi's JSON events until it settles or the deadline passes, mirroring them in the live log. A turn's tool
    calls run after the message that asked for them: their outputs belong to that message's step."""
    steps, final, tokens, finish, started = [], "", 0, None, time.monotonic()
    step, pending, buffer, settled = None, {}, b"", False
    os.set_blocking(process.stdout.fileno(), False)
    while not settled:
        if deadline and time.monotonic() > deadline:
            finish = "temps"
            live.note(live.TIME_CUT)
            break
        try:
            chunk = os.read(process.stdout.fileno(), 1 << 16)
        except BlockingIOError:
            if process.poll() is not None:
                break
            time.sleep(0.05)
            continue
        if not chunk:
            break
        buffer += chunk
        *lines, buffer = buffer.split(b"\n")
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("type")
            if kind == "message_start" and (event.get("message") or {}).get("role") == "assistant":
                step = {"reflexion": "", "reponse": "", "outils": [], "debut": round(time.monotonic() - started, 1)}
                steps.append(step)
            elif kind == "message_update" and step is not None:
                update = event.get("assistantMessageEvent") or {}
                if update.get("type") == "thinking_delta":
                    step["reflexion"] += update["delta"]
                    live.delta("reasoning_content", update["delta"])
                elif update.get("type") == "text_delta":
                    step["reponse"] += update["delta"]
                    live.delta("content", update["delta"])
            elif kind == "message_end" and (event.get("message") or {}).get("role") == "assistant" and step is not None:
                message = event["message"]
                usage = message.get("usage") or {}
                step.update(tokens=usage.get("output"), fin=message.get("stopReason"),
                            duree=round(time.monotonic() - started - step["debut"], 1))
                tokens += usage.get("output") or 0
                final, finish = text_of(message), message.get("stopReason")
            elif kind == "tool_execution_start":
                pending[event.get("toolCallId")] = (event.get("toolName"), event.get("args") or {})
            elif kind == "tool_execution_end":
                name, args = pending.pop(event.get("toolCallId"), (event.get("toolName"), {}))
                code = args.get("command") or args.get("path") or json.dumps(args, ensure_ascii=False)
                output = result_text(event.get("result"))
                live.tool(code, output, name)
                if step is not None:
                    step["outils"].append({"outil": name, "code": code, "sortie": output})
            elif kind == "agent_settled":
                settled = True
                break
    stop(process)
    return final, [], tokens, finish, steps, settled


def stop(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=5)
        except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    process.wait()
