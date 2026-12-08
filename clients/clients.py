"""The agents that can use the local Qwen4 server, and their settings for it.

    qwen4 clients                       which agents are installed, which are set up for Qwen4
    qwen4 clients add opencode pi dsh desktop
    qwen4 clients sync --port 8091 --context 131072     (qwen4 serve runs this at each start)

Each client reads the server's address and context size from its own config, never from the server, so `add`
writes them and `sync` keeps them right when the server starts with another context. Only clients already set up
for Qwen4 are touched by `sync`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

HOME = Path.home()
HERE = Path(__file__).resolve().parent
SERVED = "qwen4-35b-a3b"     # the model name clients ask for
PORT, CONTEXT = 8091, 131072
EFFORTS = ("none", "low", "high", "xhigh")   # Qwen4's own reasoning levels
METHOD = HERE / "method.md"
DSH_HOME = Path(os.environ.get("DSH_HOME") or HOME / ".dsh")
OPENCODE = HOME / ".config" / "opencode" / "opencode.json"
PI = Path(os.environ.get("PI_CODING_AGENT_DIR") or HOME / ".pi" / "agent") / "models.json"
DSH_PROFILE = DSH_HOME / "profiles" / "qwen4"
DSH_OVERLAY = DSH_PROFILE / "qwen4.patch.yml"
DESKTOP = DSH_HOME / "profiles" / "desktop" / "cordis.patch.yml"
DESKTOP_APP = Path("/Applications/DeepSeek Harness.app")


def base(port: int) -> str:
    return f"http://127.0.0.1:{port}/v1"


def max_tokens(context: int) -> int:
    return min(65536, context // 2)   # reasoning included: 32K cut long xhigh answers short


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    os.chmod(tmp, path.stat().st_mode & 0o777 if path.exists() else 0o600)
    os.replace(tmp, path)


def save_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.chmod(tmp, path.stat().st_mode & 0o777)
    os.replace(tmp, path)


# --- OpenCode -------------------------------------------------------------------------------------

def opencode_providers(config: dict, port: int) -> list:
    """Providers pointing at a local server on this port, or named qwen4."""
    found = []
    for key, provider in config.get("provider", {}).items():
        url = provider.get("options", {}).get("baseURL", "")
        if key == "qwen4" or re.fullmatch(rf"http://(127\.0\.0\.1|localhost):{port}/v1/?", url):
            found.append(provider)
    return found


def opencode_write(port: int, context: int, create: bool) -> bool:
    if not OPENCODE.exists() and not create:
        return False
    config = json.loads(OPENCODE.read_text()) if OPENCODE.exists() else {"$schema": "https://opencode.ai/config.json"}
    providers = opencode_providers(config, port)
    if not providers:
        if not create:
            return False
        providers = [config.setdefault("provider", {}).setdefault("qwen4", {
            "npm": "@ai-sdk/openai-compatible", "name": "Qwen4 local",
            "models": {SERVED: {"name": "Qwen4-35B-A3B (local)"}}})]
    output = min(32768, context // 4)   # OpenCode reserves one answer's allowance out of the context
    for provider in providers:
        provider.setdefault("options", {})["baseURL"] = base(port)
        for model in provider.setdefault("models", {}).values():
            model["limit"] = {"context": context, "input": context - output, "output": output}
            if "reasoning_effort" not in model.get("options", {}):   # a model pinned to one effort keeps it
                model["reasoning"] = True
                model["variants"] = {e: {"reasoningEffort": e} for e in EFFORTS}
    opencode_skills(config)
    save_json(OPENCODE, config)
    return True


def opencode_skills(config: dict) -> None:
    """OpenCode loads a skill found in both ~/.claude/skills and ~/.agents/skills from whichever copy it reads last,
    so its prompt changes from one session to the next and the server's prompt cache never matches: 39 s to the
    first token of every session instead of 0.1. Run with OPENCODE_DISABLE_CLAUDE_CODE_SKILLS=1, it reads
    ~/.agents/skills only; these paths add back the skills only ~/.claude/skills has, each from one place."""
    claude_root = HOME / ".claude" / "skills"
    if not claude_root.is_dir():
        return
    claude, agents = skill_dirs(claude_root), skill_dirs(HOME / ".agents" / "skills")
    skills = config.setdefault("skills", {})
    kept = [p for p in skills.get("paths", []) if not os.path.expanduser(p).startswith(str(claude_root))]
    skills["paths"] = kept + sorted(folder for name, folder in claude.items() if name not in agents)


def skill_dirs(root: Path) -> dict:
    found = {}
    for folder, _, files in sorted(os.walk(root, followlinks=True)):
        if "SKILL.md" in files:
            head = Path(folder, "SKILL.md").read_text(errors="replace")[:4096]
            name = re.search(r"^name:\s*['\"]?([^'\"\n]+?)['\"]?\s*$", head, re.M)
            if name:
                found.setdefault(name.group(1), folder)
    return found


# --- pi -------------------------------------------------------------------------------------------

def pi_write(port: int, context: int, create: bool) -> bool:
    config = json.loads(PI.read_text()) if PI.exists() else {}
    if "qwen4" not in config.get("providers", {}) and not create:
        return False
    config.setdefault("providers", {})["qwen4"] = {
        "name": "Qwen4 local",
        "baseUrl": base(port),
        "api": "openai-completions",
        "apiKey": "local",
        "models": [{
            "id": SERVED,
            "name": "Qwen4-35B-A3B (local)",
            "reasoning": True,
            # pi's "max", the default of its other models, asks for Qwen4's own default
            "thinkingLevelMap": {"off": "none", "minimal": None, "low": "low", "medium": None, "high": "high",
                                 "xhigh": "xhigh", "max": "high"},
            "input": ["text"],
            "contextWindow": context,
            "maxTokens": max_tokens(context),
            # the server renders a later system message in place: the prompt keeps its start, the server its cache
            "compat": {"supportsMidConvoSystemMessages": True},
        }],
    }
    save_json(PI, config)
    return True


# --- DeepSeek Harness: its own profile "qwen4", opened in the browser by clients/dsh.sh ------------

DSH_PACKAGE = {"name": "dsh-profile-qwen4", "private": True, "dependencies": {},
               "dsh": {"profile": {"bundles": ["@deepseek-ai/dsh-base", "@deepseek-ai/dsh-web-app"]}}}


def dsh_provider(port: int, context: int) -> dict:
    return {
        "displayName": "Qwen4 local",
        "headers": {"Authorization": "Bearer local"},   # Splash needs no key; pi-ai refuses a request without one
        "api": "openai-completions",
        "baseURL": base(port),
        "compat": {"thinkingFormat": "openai"},
        "models": [{"id": SERVED, "name": "Qwen4-35B-A3B (local)", "contextWindow": context,
                    "maxTokens": max_tokens(context), "input": ["text"],
                    "reasoningEfforts": {"off": "none", "low": "low", "high": "high", "xhigh": "xhigh"}}],
    }


def dsh_write(port: int, context: int, create: bool) -> bool:
    """The profile is a copy of dsh's web profile; the model and the method come from an overlay passed with
    --patch, so the profile's own cordis.patch.yml, where dsh's settings page saves, stays the user's. JSON is YAML.
    A row's config replaces the bundle's whole config for that row, hence the web bundle's persona prefix restated."""
    if not DSH_OVERLAY.exists() and not create:
        return False
    if not (DSH_PROFILE / "package.json").exists():
        save_json(DSH_PROFILE / "package.json", DSH_PACKAGE)
        (DSH_PROFILE / "cordis.yml").write_text("# dsh profile root: an empty entry list.\n[]\n")
        (DSH_PROFILE / "cordis.patch.yml").write_text("# Your patch layer; the model comes from qwen4.patch.yml.\n[]\n")
        (DSH_PROFILE / "pnpm-workspace.yaml").write_text("packages:\n  - .\n\nnodeLinker: hoisted\nautoInstallPeers: false\n")
    rows = [
        {"id": "llm-pi-ai", "config": {"providers": {"qwen4": dsh_provider(port, context)}}},
        {"id": "agent-default-model", "config": {"provider": "qwen4", "model": SERVED, "reasoningEffort": "xhigh"}},
        {"id": "system-prompt", "config": {"personaPrefix": "You are a coding agent powered by the {{model}} model.",
                                           "personaSuffix": METHOD.read_text().strip()}},
    ]
    save_json(DSH_OVERLAY, rows)
    return True


# --- DeepSeek Desktop: one more provider in its profile, the user's other models untouched ----------

DESKTOP_ROW = re.compile(r"^- id: llm-pi-ai\n(?:  .*\n|\n)*?    providers:\n", re.M)
DESKTOP_BLOCK = re.compile(r"^      qwen4:\n(?:(?:        .*)?\n)*", re.M)


def desktop_block(port: int, context: int) -> str:
    return (f"      qwen4:\n        displayName: Qwen4 local\n        api: openai-completions\n"
            f"        baseURL: {base(port)}\n        headers:\n          Authorization: Bearer local\n"
            f"        compat:\n          thinkingFormat: openai\n        models:\n          - id: {SERVED}\n"
            f"            name: Qwen4-35B-A3B (local)\n            contextWindow: {context}\n"
            f"            maxTokens: {max_tokens(context)}\n            input:\n              - text\n"
            f"            reasoningEfforts:\n              \"off\": none\n              low: low\n"
            f"              high: high\n              xhigh: xhigh\n")


def desktop_write(port: int, context: int, create: bool) -> bool:
    if not DESKTOP.exists():
        if create:
            raise SystemExit("DeepSeek Desktop has no profile yet: open the app once, then run this again")
        return False
    text = DESKTOP.read_text()
    block = desktop_block(port, context)
    if DESKTOP_BLOCK.search(text):
        new = DESKTOP_BLOCK.sub(lambda _: block, text, count=1)
    elif not create:
        return False
    elif DESKTOP_ROW.search(text):
        new = DESKTOP_ROW.sub(lambda m: m.group(0) + block, text, count=1)
    elif re.search(r"^- id: llm-pi-ai$", text, re.M):
        raise SystemExit("DeepSeek Desktop's provider settings have an unexpected shape: add Qwen4 from its "
                         f"Models page instead (OpenAI-compatible, {base(port)}, model {SERVED})")
    else:
        new = text.rstrip("\n") + "\n- id: llm-pi-ai\n  name: \"@deepseek-ai/dsh-llm-pi-ai\"\n  config:\n" \
                                  "    providers:\n" + block
    if new != text:
        backup = DESKTOP.with_name(DESKTOP.name + ".before-qwen4")
        if not backup.exists():
            shutil.copy2(DESKTOP, backup)
        save_text(DESKTOP, new)
    return True


# --- all of them ----------------------------------------------------------------------------------

CLIENTS = {
    "opencode": ("OpenCode", lambda: shutil.which("opencode") or OPENCODE.exists(), opencode_write,
                 lambda: OPENCODE.exists() and bool(opencode_providers(json.loads(OPENCODE.read_text()), PORT))),
    "pi": ("pi", lambda: shutil.which("pi") or PI.parent.exists(), pi_write,
           lambda: PI.exists() and "qwen4" in json.loads(PI.read_text()).get("providers", {})),
    "dsh": ("DeepSeek Harness", lambda: shutil.which("dsh"), dsh_write, DSH_OVERLAY.exists),
    "desktop": ("DeepSeek Desktop", lambda: DESKTOP_APP.exists() or DESKTOP.exists(), desktop_write,
                lambda: DESKTOP.exists() and bool(DESKTOP_BLOCK.search(DESKTOP.read_text()))),
}
HOW = {"opencode": "opencode, then pick Qwen4-35B-A3B (local)", "pi": "qwen4 pi", "dsh": "qwen4 dsh",
       "desktop": "restart DeepSeek Desktop, then pick Qwen4-35B-A3B (local)"}


def status() -> list:
    """(key, label, installed, configured) for every client."""
    rows = []
    for key, (label, installed, _, configured) in CLIENTS.items():
        try:
            done = bool(configured())
        except (ValueError, OSError):
            done = False
        rows.append((key, label, bool(installed()), done))
    return rows


def add(keys, port: int = PORT, context: int = CONTEXT) -> list:
    """The keys of the clients now set up."""
    return [k for k in keys if CLIENTS[k][2](port, context, True)]


def sync(port: int, context: int) -> list:
    done = []
    for key, (label, _, write, _) in CLIENTS.items():
        try:
            if write(port, context, False):
                done.append(label)
        except (ValueError, OSError, SystemExit) as error:
            print(f"{label} not updated: {error}")
    return done


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(prog="qwen4 clients", description=__doc__.split("\n")[0])
    parser.add_argument("action", nargs="?", choices=("add", "sync"))
    parser.add_argument("names", nargs="*", metavar="CLIENT", help=", ".join(CLIENTS))
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--context", type=int, default=CONTEXT)
    args = parser.parse_args(argv)
    unknown = [n for n in args.names if n not in CLIENTS]
    if unknown or (args.action == "add" and not args.names):
        parser.error(f"name one or more of: {', '.join(CLIENTS)}")
    if args.action is None:
        for key, label, installed, configured in status():
            state = "set up for Qwen4" if configured else "installed" if installed else "not installed"
            print(f"{label:18} {state:18} {'qwen4 clients add ' + key if installed and not configured else ''}")
        return 0
    if args.action == "sync":
        done = sync(args.port, args.context)
        if done:
            print(", ".join(done), f"set to this server, {args.context // 1024}K context")
        return 0
    for name in args.names:
        print(f"{CLIENTS[name][0]}: set up. Use it: {HOW[name]}" if name in add([name], args.port, args.context)
              else f"{CLIENTS[name][0]}: nothing to change")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
