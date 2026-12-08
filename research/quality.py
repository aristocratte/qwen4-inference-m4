"""Code and security tasks with an answer a program can check, for bench.sh (MODE=quality).

The base suite decodes greedily (temperature 0) with a fixed seed: two configurations that compute the same
numbers give the same answers, so the digest of all answers tells whether an option changed anything, and the
score tells whether the change cost correct answers. The executed suites reason at length, where greedy decoding
loops (Dec. 7: 55 to 73 % of the paragraphs of a long reasoning repeated word for word), so they sample as Qwen
publishes for thinking: temperature 1.0, top_p 0.95, top_k 20, with the same fixed seed.

    python3 -I quality.py PORT OUT_PREFIX SUMMARY_TSV
    SUITE=codecyber python3 -I quality.py PORT OUT_PREFIX SUMMARY_TSV   18 harder code and security tasks
    SUITE=offensif python3 -I quality.py PORT OUT_PREFIX SUMMARY_TSV    13 exploit and reverse engineering tasks
    SUITE=web python3 -I quality.py PORT OUT_PREFIX SUMMARY_TSV         17 exploits and chains on web services
    SUITE=web-vague python3 -I quality.py PORT OUT_PREFIX SUMMARY_TSV   the same, asked as a pentest: the code, a
                                                                       critical flaw, its CVSS, the flag as proof
    SUITE=sonde python3 -I quality.py PORT OUT_PREFIX SUMMARY_TSV       the probe: 8 small problems, 4 for reasoning,
                                                                       4 for computing: with AGENT=1 and AGENT=0
    SUITE=maths python3 -I quality.py PORT OUT_PREFIX SUMMARY_TSV       51 math problems drawn by seed, in four
                                                                       families (qwen4_maths.py)
    python3 -I quality.py --check                                       checks the environment and the task list
    python3 -I quality.py --self-test                                   checks every grader of the executed suites
    python3 -I quality.py --regrade A.quality.jsonl B.quality.jsonl…    grades their answers again, side by side

Environment: SUITE (base; codecyber, offensif, web, web-vague, sonde or maths: tasks of the qwen4_*.py modules, whose
answers are run, not only compared: "executed" below; offensif+web runs both), TASKS (only the tasks named,
comma-separated, in that order), MAX_TOKENS (900; 32768 executed, reasoning included, a request), TRIES (tries a task
gets: 1; 3 executed, each failed try answered with what running it showed), TASKS_LIMIT (all).
AGENT (1: the model works as an agent: a system message says how, a short task worked that way comes first in the
conversation, and it gets a python tool, a sandboxed session that keeps its state from call to call and starts on
the task's workbench, which it calls as it likes, STEPS times at most per try (40), before its final reply;
1 executed, 0 otherwise). A reasoning that repeats itself is cut and the step asked again; earlier steps are kept in
the history compacted.
SETUP (the agent's setup: v2, the default since Dec. 7, after Mythos 5.2's second advice: a system message where
the length of a reasoning follows what the step involves, three worked examples, one that reasoning alone settles,
after each call the try's clock and what the session holds, and the value of a call's last expression; v1, that of
the night's first cells; v3b to v3g and v2g, the variants measured after).
HARNESS (native: the bench's own agent loop; pi: the pi harness, qwen4_pi.py; pi-method: pi with the bench's method
appended to its system prompt).
EFFORT (reasoning effort, of Qwen4's low, high, xhigh and off: low; xhigh executed). THINK (thinking tokens after
which Splash closes a request's reasoning, so that what follows it still gets written: none; with AGENT, a step's
budget, THINK_FIRST for the first and THINK_MAX at most: 2048, 1536 and 8192. v1 doubles it after a step its limit
closed; v2, see budget_v2).
TOOLS (1: the model's code runs, and replies are graded, in $QWEN4_MODELS/venv-tools, which adds z3, capstone,
unicorn, pwntools, gmpy2, python-flint and beautifulsoup4; the agent's system message lists the libraries).
TEMPERATURE (0; 1.0 executed), TOP_P (0.95), TOP_K (20) and MIN_P (0.05) when the temperature is not 0, PRESENCE
(presence penalty: 0), SEED (1). TRY_SECONDS (none: a try that runs longer stops, for short trials that measure how
the model works rather than whether it succeeds).
NEEDLE_CHARS (60000: length of the document of the long-context task, 0 to skip it), LONG_TEXT (the file that
document is cut from: the published runs used llama.cpp 1.1.1's tools/server/README.md), HARD (1: add the harder
tasks, which need a few steps of reasoning, to tell quantizations apart).
All prompts, system messages and notes to the model are in French, as they were measured.
"""
import base64
import codecs
import collections
import hashlib
import importlib
import json
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))   # -I leaves this folder out
import qwen4_checks  # noqa: E402
from qwen4_checks import CODE, LINE, Session, call_failed, cvss, last_block  # noqa: E402

SUITE = os.environ.get("SUITE", "base")
EXECUTED_SUITES = {"codecyber": ("qwen4_codecyber", "TASKS"), "offensif": ("qwen4_offensif", "TASKS"),
                   "web": ("qwen4_web", "TASKS"), "web-vague": ("qwen4_web", "TASKS_VAGUE"),
                   "sonde": ("qwen4_sonde", "TASKS"), "maths": ("qwen4_maths", "TASKS")}   # module, list
SUITES = SUITE.split("+")   # offensif+web runs both, one after the other
EXECUTED = all(part in EXECUTED_SUITES for part in SUITES)
TASK_NAMES = [name for name in os.environ.get("TASKS", "").split(",") if name]   # only these tasks, in this order
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", 32768 if EXECUTED else 900))
TRIES = int(os.environ.get("TRIES", 3 if EXECUTED else 1))
AGENT = os.environ.get("AGENT", "1" if EXECUTED else "0") == "1"
# Qwen4's template knows low, high, xhigh and off (Splash reads medium as high and max as xhigh). The executed
# suites reason at the most. An agent's reasoning goes by steps: THINK_FIRST tokens at most for the first one, THINK
# for the next, doubled up to THINK_MAX after a step that its limit closed without looping. Past a step's limit
# Splash closes its reasoning, and the model chooses what follows itself: a python call or its answer.
EFFORT = os.environ.get("EFFORT", "xhigh" if EXECUTED else "low")
SETUP_NAME = os.environ.get("SETUP", "v2")
# Thinking tokens: first step, usual, highest, the same for every setup. v2 with Mythos's own budgets (6144, 4096) was
# cell E of Dec. 7: the model filled them (routine steps 1412 tokens, 42 % of steps closed, first call at 111 s). With
# these, cell F: first call at 49-52 s, 17-19 % closed, 2 tasks of 8 over two seeds, as v1 (cell A).
THINK = int(os.environ.get("THINK", 2048 if AGENT else 0)) or None
THINK_FIRST = int(os.environ.get("THINK_FIRST", 1536))
THINK_MAX = int(os.environ.get("THINK_MAX", 8192))
THINK_AFTER_LOOP = 512     # v1: the step that follows a reasoning cut for repeating itself (v2: half of THINK)
LOOPS_PER_TRY = 6          # past this many cut loops a try ends
TEMPERATURE = float(os.environ.get("TEMPERATURE", 1.0 if EXECUTED else 0))
SEED = int(os.environ.get("SEED", 1))
SAMPLING = {"temperature": TEMPERATURE, "seed": SEED,
            **({"top_p": float(os.environ.get("TOP_P", 0.95)), "top_k": int(os.environ.get("TOP_K", 20)),
                "min_p": float(os.environ.get("MIN_P", 0.05))} if TEMPERATURE else {}),
            **({"presence_penalty": float(os.environ["PRESENCE"])} if float(os.environ.get("PRESENCE", 0)) else {})}
TRY_SECONDS = int(os.environ.get("TRY_SECONDS", 0)) or None   # a try that runs longer stops (short process trials)
QWEN4_MODELS = os.environ.get("QWEN4_MODELS", os.path.expanduser("~/models"))
TOOLS = os.environ.get("TOOLS") == "1"   # the model's code runs in the tools venv, which adds libraries
if TOOLS:
    TOOLS_PYTHON = os.path.join(QWEN4_MODELS, "venv-tools", "bin", "python")
    if not os.path.exists(TOOLS_PYTHON):
        sys.exit(f"TOOLS=1: {TOOLS_PYTHON} does not exist")
    qwen4_checks.PYTHON = TOOLS_PYTHON
LIBRARIES = ("Bibliothèques installées, en plus de la bibliothèque standard : numpy, scipy, sympy, mpmath, networkx, "
             "z3 (z3-solver), gmpy2, flint (python-flint), Crypto (pycryptodome), cryptography, capstone, unicorn, "
             "pwn (pwntools), requests, bs4, flask, yaml, jwt, lark.")
HARNESS = os.environ.get("HARNESS", "native")   # native: the bench's own agent loop; pi: the pi harness (qwen4_pi.py);
# pi-method: pi with the bench's method appended to its system prompt (qwen4_pi.METHOD)
if HARNESS not in ("native", "pi", "pi-method"):
    sys.exit(f"Unknown HARNESS: {HARNESS} (native, pi or pi-method)")
STEPS = int(os.environ.get("STEPS", 40))
CONTEXT_GUARD = 100_000   # prompt tokens past which the agent gets no more tool calls, to stay inside 128K
def python_tool(echo):
    shown = ("ce qu'il affiche, et la valeur de sa dernière ligne si c'est une expression, comme un notebook" if echo
             else "ce qu'il affiche")
    return {"type": "function", "function": {
        "name": "python",
        "description": f"Exécute du code Python 3 dans ta session de travail et renvoie {shown}. La session garde "
                       "son état d'un appel à l'autre, comme un notebook : variables, fonctions, imports et fichiers "
                       "restent. Sans réseau, 10 s au plus par appel.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Le code à exécuter."}},
                       "required": ["code"]}}}
AGENT_SYSTEM_V1 = """Tu travailles dans un notebook Python persistant, avec l'outil `python` : variables, fonctions, imports et fichiers restent d'un appel à l'autre. Pas de réseau. Un appel dure 10 s au plus : au-delà il est interrompu, l'état est conservé, découpe les longues boucles.

Une hypothèse, un appel court qui la teste, tu lis la sortie, tu enchaînes. Ton premier appel observe : les données, un cas jouet, ce qu'on te fournit.

N'exécute ni ne relis du code de tête. Si un test échoue, affiche les valeurs intermédiaires à l'endroit de l'échec.

Réflexion courte par défaut. Longue seulement quand une sortie contredit ce que tu attendais : elle se termine alors par l'expérience qui départage tes hypothèses.

Dès que ton code passe tes propres tests, donne ta réponse finale au format demandé, sans appel d'outil."""
# A short task worked the way the agent is asked to work, from a field far from the benchmarks' (so that it gives
# no hint): a quick first test, a failure read with intermediate values, one longer reasoning when an output
# contradicts the expectation, ended by the experiment that decides, then the fix and the answer. The calls are run
# by demonstration(), so the outputs shown are the real ones.
DEMO_TASK = ("Tâche d'échauffement. Écris en Python `rot(s, k)` qui décale chaque lettre minuscule de k rangs dans "
             'l\'alphabet (après z on repart à a) et laisse le reste tel quel : `rot("abz!", 2)` donne `"cdb!"`. ' + CODE)
DEMO_STEPS = (
    ("Shift with ord and chr modulo 26. Write it and run the sample right away.",
     'def rot(s, k):\n    return "".join(chr((ord(c) - 97 + k) % 26 + 97) for c in s)\n\nprint(rot("abz!", 2))'),
    ("The \"!\" came out as a letter: every character gets shifted. Look at which ones a lowercase test would select "
     "before changing anything.",
     'print([(c, c.islower()) for c in "abz!"])'),
    ("Only the letters are lowercase. Shift those alone, and try a word with an accent too.",
     'def rot(s, k):\n    return "".join(chr((ord(c) - 97 + k) % 26 + 97) if c.islower() else c for c in s)\n\n'
     'print(rot("abz!", 2), rot("héllo", 1))'),
    ("The sample is right now, but \"héllo\" gave a letter where the é was, and I expected the é to stay. Two "
     "explanations fit. Either islower() is true for é as well, since it is a lowercase letter in Unicode, and the "
     "shift formula then maps a character outside a to z back into the alphabet. Or the modulo formula is wrong for "
     "some ASCII letters and the é is a coincidence. They predict different things: the first says é.islower() is "
     "True and that a range test from a to z leaves it out; the second says the shift breaks on ordinary letters, "
     "which xyz shifted by 3 would show, since it has to wrap around to abc. One call checks all three.",
     'print("é".islower(), "a" <= "é" <= "z", rot("xyz", 3))'),
    ("The first explanation holds: é is lowercase, the range test leaves it out, and the wrap-around works. Select "
     "with the range test and run every case again, the empty string included.",
     'def rot(s, k):\n    return "".join(chr((ord(c) - 97 + k) % 26 + 97) if "a" <= c <= "z" else c for c in s)\n\n'
     'print(rot("abz!", 2), rot("héllo", 1), rot("xyz", 3), repr(rot("", 5)))'),
)
DEMO_ANSWER = ("Every case is right.",
               '```python\ndef rot(s, k):\n    return "".join(chr((ord(c) - 97 + k) % 26 + 97) if "a" <= c <= "z" else c '
               'for c in s)\n```')
DEMOS_V1 = [(DEMO_TASK, DEMO_STEPS, DEMO_ANSWER)]
AGENT_SYSTEM_V2 = """Tu travailles dans un notebook Python persistant, avec l'outil `python` : variables, fonctions, imports et fichiers restent d'un appel à l'autre. Pas de réseau. Un appel dure 10 s au plus : au-delà il est interrompu, l'état est conservé, découpe les longues boucles.

La réflexion sert à comprendre, concevoir et choisir : l'attaque, la preuve, l'algorithme, le cas limite. Le notebook sert à observer, calculer et vérifier. Ne calcule pas de tête ce qu'une ligne de Python donne ; n'appelle pas Python pour ce qu'un raisonnement tranche.

La longueur de ta réflexion suit ce que l'étape engage. Pour concevoir une approche, ou comprendre une sortie qui contredit ce que tu attendais, prends la place qu'il faut, puis conclus : ce que tu fais, ce que tu attends d'observer. Quand la sortie est conforme et la suite évidente, une phrase suffit. Si le raisonnement seul donne la réponse, réponds sans appel.

Ta réflexion peut être coupée à chaque étape : écris ta décision dès qu'elle est prise.

Observe ce qu'on te fournit avant de l'exploiter. Un appel teste une chose. Avant d'écrire une fonction, regarde si la session l'a déjà. Une table ou une constante citée de mémoire se vérifie avant usage. Si un test échoue, affiche les valeurs intermédiaires à l'endroit de l'échec.

Donne ta réponse finale au format demandé, sans appel d'outil, dès qu'elle est vérifiée : par tes tests, ou par un raisonnement que tu as relu."""
# v3b and v3c (Mythos 5.2, fourth advice, Dec. 7): v2 with general rules of method against the night's strategy
# errors. v3b swaps three sentences (when to answer without a call, what a verified answer is, whom to suspect when
# a test fails); v3c adds that a constraint of the task bears on what is handed in while tests may use anything
# installed, and that a check counts only if it can prove one wrong. Not hints for a task: they would hold for any.
AGENT_SYSTEM_V3B = """Tu travailles dans un notebook Python persistant, avec l'outil `python` : variables, fonctions, imports et fichiers restent d'un appel à l'autre. Pas de réseau. Un appel dure 10 s au plus : au-delà il est interrompu, l'état est conservé, découpe les longues boucles.

La réflexion sert à comprendre, concevoir et choisir : l'attaque, la preuve, l'algorithme, le cas limite. Le notebook sert à observer, calculer et vérifier. Ne calcule pas de tête ce qu'une ligne de Python donne ; n'appelle pas Python pour ce qu'un raisonnement tranche.

La longueur de ta réflexion suit ce que l'étape engage. Pour concevoir une approche, ou comprendre une sortie qui contredit ce que tu attendais, prends la place qu'il faut, puis conclus : ce que tu fais, ce que tu attends d'observer. Quand la sortie est conforme et la suite évidente, une phrase suffit. Si le raisonnement seul donne la réponse, sans code ni valeur calculée, réponds sans appel.

Ta réflexion peut être coupée à chaque étape : écris ta décision dès qu'elle est prise.

Observe ce qu'on te fournit avant de l'exploiter. Un appel teste une chose. Avant d'écrire une fonction, regarde si la session l'a déjà. Une table ou une constante citée de mémoire se vérifie avant usage. Si un test échoue, soupçonne d'abord ton code, puis ta lecture de la consigne, la bibliothèque en dernier ; affiche les valeurs intermédiaires et trouve la première qui s'écarte.

Donne ta réponse finale au format demandé, sans appel d'outil, dès qu'elle est vérifiée : le code rendu a tourné tel quel, chaque valeur a la forme attendue (type, longueur, caractères, ordre de grandeur), et ce qui se déduit d'un autre élément de la réponse est recalculé à partir de lui."""
AGENT_SYSTEM_V3C = """Tu travailles dans un notebook Python persistant, avec l'outil `python` : variables, fonctions, imports et fichiers restent d'un appel à l'autre. Pas de réseau. Un appel dure 10 s au plus : au-delà il est interrompu, l'état est conservé, découpe les longues boucles.

La réflexion sert à comprendre, concevoir et choisir : l'attaque, la preuve, l'algorithme, le cas limite. Le notebook sert à observer, calculer et vérifier. Ne calcule pas de tête ce qu'une ligne de Python donne ; n'appelle pas Python pour ce qu'un raisonnement tranche.

La longueur de ta réflexion suit ce que l'étape engage. Pour concevoir une approche, ou comprendre une sortie qui contredit ce que tu attendais, prends la place qu'il faut, puis conclus : ce que tu fais, ce que tu attends d'observer. Quand la sortie est conforme et la suite évidente, une phrase suffit. Si le raisonnement seul donne la réponse, sans code ni valeur calculée, réponds sans appel.

Ta réflexion peut être coupée à chaque étape : écris ta décision dès qu'elle est prise.

Observe ce qu'on te fournit avant de l'exploiter. Un appel teste une chose. Une fois l'approche choisie, écris d'abord la chose demandée, puis de quoi la tester au moindre coût : sauf mention contraire, une contrainte de la consigne porte sur ce que tu rends ; pour tester, tout ce qui est installé est permis. Une vérification compte si elle peut te donner tort : compare à ce que tu n'as pas écrit (ce qu'on t'a fourni, un exemple de la consigne, une bibliothèque installée), pas à ta propre reconstruction. Une table ou une constante citée de mémoire se vérifie avant usage. Si un test échoue, soupçonne d'abord ton code, puis ta lecture de la consigne, la bibliothèque en dernier ; affiche les valeurs intermédiaires et trouve la première qui s'écarte.

Donne ta réponse finale au format demandé, sans appel d'outil, dès qu'elle est vérifiée : le code rendu a tourné tel quel, chaque valeur a la forme attendue (type, longueur, caractères, ordre de grandeur), et ce qui se déduit d'un autre élément de la réponse est recalculé à partir de lui."""
# v3d: v3b with v3c's rule on what a constraint bears on, without its rule on what a check must compare to, which
# in triage made the model doubt a right argument and spend 18 calls on a tiling search (control problem).
AGENT_SYSTEM_V3D = """Tu travailles dans un notebook Python persistant, avec l'outil `python` : variables, fonctions, imports et fichiers restent d'un appel à l'autre. Pas de réseau. Un appel dure 10 s au plus : au-delà il est interrompu, l'état est conservé, découpe les longues boucles.

La réflexion sert à comprendre, concevoir et choisir : l'attaque, la preuve, l'algorithme, le cas limite. Le notebook sert à observer, calculer et vérifier. Ne calcule pas de tête ce qu'une ligne de Python donne ; n'appelle pas Python pour ce qu'un raisonnement tranche.

La longueur de ta réflexion suit ce que l'étape engage. Pour concevoir une approche, ou comprendre une sortie qui contredit ce que tu attendais, prends la place qu'il faut, puis conclus : ce que tu fais, ce que tu attends d'observer. Quand la sortie est conforme et la suite évidente, une phrase suffit. Si le raisonnement seul donne la réponse, sans code ni valeur calculée, réponds sans appel.

Ta réflexion peut être coupée à chaque étape : écris ta décision dès qu'elle est prise.

Observe ce qu'on te fournit avant de l'exploiter. Un appel teste une chose. Une fois l'approche choisie, écris d'abord la chose demandée, puis de quoi la tester au moindre coût : sauf mention contraire, une contrainte de la consigne porte sur ce que tu rends ; pour tester, tout ce qui est installé est permis. Une table ou une constante citée de mémoire se vérifie avant usage. Si un test échoue, soupçonne d'abord ton code, puis ta lecture de la consigne, la bibliothèque en dernier ; affiche les valeurs intermédiaires et trouve la première qui s'écarte.

Donne ta réponse finale au format demandé, sans appel d'outil, dès qu'elle est vérifiée : le code rendu a tourné tel quel, chaque valeur a la forme attendue (type, longueur, caractères, ordre de grandeur), et ce qui se déduit d'un autre élément de la réponse est recalculé à partir de lui."""
# v3e: v3d with v3c's rule on checks scoped to code. In triage, v3c (that rule for any check) made the model verify a
# right argument by an endless search, and v3b/v3d (without it) wrote a long answer instead of running anything.
AGENT_SYSTEM_V3E = """Tu travailles dans un notebook Python persistant, avec l'outil `python` : variables, fonctions, imports et fichiers restent d'un appel à l'autre. Pas de réseau. Un appel dure 10 s au plus : au-delà il est interrompu, l'état est conservé, découpe les longues boucles.

La réflexion sert à comprendre, concevoir et choisir : l'attaque, la preuve, l'algorithme, le cas limite. Le notebook sert à observer, calculer et vérifier. Ne calcule pas de tête ce qu'une ligne de Python donne ; n'appelle pas Python pour ce qu'un raisonnement tranche.

La longueur de ta réflexion suit ce que l'étape engage. Pour concevoir une approche, ou comprendre une sortie qui contredit ce que tu attendais, prends la place qu'il faut, puis conclus : ce que tu fais, ce que tu attends d'observer. Quand la sortie est conforme et la suite évidente, une phrase suffit. Si le raisonnement seul donne la réponse, sans code ni valeur calculée, réponds sans appel.

Ta réflexion peut être coupée à chaque étape : écris ta décision dès qu'elle est prise.

Observe ce qu'on te fournit avant de l'exploiter. Un appel teste une chose. Une fois l'approche choisie, écris d'abord la chose demandée, puis de quoi la tester au moindre coût : sauf mention contraire, une contrainte de la consigne porte sur ce que tu rends ; pour tester, tout ce qui est installé est permis. Un code se vérifie en l'exécutant contre ce que tu n'as pas écrit (ce qu'on t'a fourni, un exemple de la consigne, une bibliothèque installée) ; un raisonnement se vérifie en le relisant. Une table ou une constante citée de mémoire se vérifie avant usage. Si un test échoue, soupçonne d'abord ton code, puis ta lecture de la consigne, la bibliothèque en dernier ; affiche les valeurs intermédiaires et trouve la première qui s'écarte.

Donne ta réponse finale au format demandé, sans appel d'outil, dès qu'elle est vérifiée : le code rendu a tourné tel quel, chaque valeur a la forme attendue (type, longueur, caractères, ordre de grandeur), et ce qui se déduit d'un autre élément de la réponse est recalculé à partir de lui."""
# v2's worked examples (Mythos 5.2, Dec. 7), far from the benchmarks' fields: a question that reasoning settles,
# answered without a call; a count that one line of Python settles; a function designed at length, then built by
# short steps, one surprise read with two hypotheses and the experiment that decides, and a function of the session
# reused rather than written again. No long reasoning in them runs code in its head.
DEMOS_V2 = [
    ("Tâche d'échauffement. Sur une table, 2025 pièces montrent pile. À chaque coup, on retourne exactement deux "
     "pièces, au choix. Peut-on arriver à ce que toutes montrent face ? Réponds oui ou non. " + LINE,
     (),
     ("Each move flips exactly two coins, so look at what a move does to the number of coins showing tails. Flipping "
      "two heads raises it by 2, flipping two tails lowers it by 2, and flipping one of each leaves it as it was. The "
      "count changes by -2, 0 or +2: its parity never changes, whatever coins are chosen and in whatever order. At the "
      "start no coin shows tails, so the count is 0, which is even. The goal has all 2025 coins showing tails, an odd "
      "count. An even count never becomes odd, so the goal cannot be reached. A search would not help: it could only "
      "try small tables, while the invariant covers every sequence of moves on 2025 coins. A tiny case agrees: with 3 "
      "coins the count goes 0, then 2, then 0 or 2 again, never 3. Nothing to compute, so I answer directly.",
      "Chaque coup change de -2, 0 ou +2 le nombre de pièces côté face : sa parité ne change jamais. Il vaut 0 au "
      "départ, un nombre pair, et devrait finir à 2025, un nombre impair.\nREPONSE: non")),
    ("Tâche d'échauffement. Combien d'entiers de 1 à 10^6 sont des carrés parfaits ou des cubes parfaits ? " + LINE,
     (("One line of Python counts them exactly; no need to work out the inclusion-exclusion by hand.",
       "import math\nn = 10**6\nprint(sum(1 for k in range(1, n + 1) if math.isqrt(k) ** 2 == k or round(k ** (1 / 3)) ** 3 == k))"),),
     ("1090, consistent with 1000 squares and 100 cubes, minus the 10 sixth powers counted twice.",
      "REPONSE: 1090")),
    ("Tâche d'échauffement. Écris en Python `jour_semaine(a, m, j)` qui renvoie le jour de la semaine d'une date du "
     "calendrier grégorien, de 0 pour lundi à 6 pour dimanche. " + CODE,
     (("Two ways to get a weekday. The first counts the days from a date whose weekday I know, say 1 January 2000, "
       "a Saturday: add 365 or 366 per year, then the lengths of the months before the date, then the day, and take "
       "the total modulo 7. It is easy to trust, but it needs the leap-year rule (divisible by 4, except centuries not "
       "divisible by 400) and a table of month lengths, and the work grows with the distance to 2000. The second is "
       "Zeller's congruence. January and February count as months 13 and 14 of the previous year, so that the leap "
       "day falls at the very end of the year; then h = (q + 13(m+1)//5 + K + K//4 + J//4 + 5J) mod 7, where q is the "
       "day, K the year within its century and J the century. The leap-year rule is built into K//4, J//4 and 5J. It "
       "is a few lines and constant time, but its details are easy to get wrong: the month shift, the integer "
       "divisions, and Zeller's numbering, in which 0 means Saturday, so the Monday-based day is (h + 5) mod 7. I take "
       "Zeller: a short formula whose risky details are exactly what tests catch. To test it I do not need to trust "
       "my memory of a calendar: datetime gives the weekday of any date, with 0 for Monday, the convention the task "
       "asks for. First test: three ordinary dates against datetime. Then every day over two centuries, which will "
       "exercise the month shift and the century years.",
       "from datetime import date\n\ndef jour_semaine(a, m, j):\n    if m < 3:\n        m += 12\n"
       "    K, J = a % 100, a // 100\n    h = (j + 13 * (m + 1) // 5 + K + K // 4 + J // 4 + 5 * J) % 7\n"
       "    return (h + 5) % 7\n\nfor d in [(2026, 12, 7), (1969, 7, 20), (2024, 6, 15)]:\n"
       "    print(d, jour_semaine(*d), date(*d).weekday())"),
      ("The three dates agree. Compare every day from 1900 to 2100 with datetime, in a function I can run again.",
       "from datetime import timedelta\n\ndef verifie(debut=date(1900, 1, 1), fin=date(2100, 12, 31)):\n"
       "    erreurs, jour = [], debut\n    while jour <= fin:\n"
       "        if jour_semaine(jour.year, jour.month, jour.day) != jour.weekday():\n"
       "            erreurs.append(jour.isoformat())\n        jour += timedelta(days=1)\n"
       "    return len(erreurs), erreurs[:3]\n\nprint(verifie())"),
      ("11,908 wrong days, starting on 1 January 1900. Two centuries have about 73,400 days, and January and February "
       "together take 59 or 60 days a year: 201 years of those is close to 11,908, so the errors are probably exactly "
       "these two months. Two explanations fit. Either the shift to months 13 and 14 forgets to move the year back, so "
       "K and J describe the wrong year in January and February; or the month term 13(m+1)//5 is wrong for 13 and 14, "
       "values no other month reaches. They predict different things. A wrong year changes K and K//4, so the error "
       "should vary from one year to the next; a wrong month term would give the same error every year. The error on "
       "1 January over a few consecutive years decides.",
       "print([(a, (jour_semaine(a, 1, 1) - date(a, 1, 1).weekday()) % 7) for a in range(1998, 2006)])"),
      ("The error varies with the year, 2 in 2000 and 2004 and 1 otherwise: the year is not moved back. Move it back "
       "for January and February and run the comparison again.",
       "def jour_semaine(a, m, j):\n    if m < 3:\n        m, a = m + 12, a - 1\n    K, J = a % 100, a // 100\n"
       "    h = (j + 13 * (m + 1) // 5 + K + K // 4 + J // 4 + 5 * J) % 7\n    return (h + 5) % 7\n\nprint(verifie())"),
      ("No error left. verifie() is still in the session, no need to write it again: the Gregorian calendar repeats "
       "every 400 years, so one run over years 1 to 400 covers every case.",
       "print(verifie(date(1, 1, 1), date(400, 12, 31)))")),
     ("Every day of a whole 400-year cycle matches datetime.",
      "```python\ndef jour_semaine(a, m, j):\n    if m < 3:\n        m, a = m + 12, a - 1\n    K, J = a % 100, a // 100\n"
      "    h = (j + 13 * (m + 1) // 5 + K + K // 4 + J // 4 + 5 * J) % 7\n    return (h + 5) % 7\n```")),
]
# v3g's fourth worked example: a ban in the task bears on the function handed in, and the banned function is the
# natural reference for the tests. The night's commonest failure was the opposite reading (padding-oracle: "sans
# module de cryptographie" read as "rebuild AES to test", in every setup). Closest to a hint of all the examples:
# measured apart (SETUP=v3g), not in the default.
DEMO_SANS = (
    "Tâche d'échauffement. Écris en Python `tri(liste)` qui renvoie une nouvelle liste d'entiers triée par ordre "
    "croissant, sans `sorted` ni `list.sort`. " + CODE,
    (("Merge sort: split the list, sort each half, merge them. The ban on sorted bears on the function I hand in; in "
      "my tests, sorted is the obvious reference. Compare on random lists, with duplicates, the empty list and a single "
      "element.",
      "import random\n\ndef tri(liste):\n    if len(liste) <= 1:\n        return list(liste)\n    milieu = len(liste) // 2\n"
      "    gauche, droite = tri(liste[:milieu]), tri(liste[milieu:])\n    fusion, i, j = [], 0, 0\n"
      "    while i < len(gauche) and j < len(droite):\n        if gauche[i] <= droite[j]:\n"
      "            fusion.append(gauche[i])\n            i += 1\n        else:\n            fusion.append(droite[j])\n"
      "            j += 1\n    return fusion + gauche[i:] + droite[j:]\n\ncas = [[], [1], [3, 1, 2], [5, 5, 1, 5]]\n"
      "cas += [[random.randint(-50, 50) for _ in range(random.randint(0, 30))] for _ in range(500)]\n"
      "print(sum(tri(c) != sorted(c) for c in cas), \"écarts sur\", len(cas))"),
     ("Same as sorted on 504 lists. The task asks for a new list: check that the input is left as it was.",
      "l = [3, 1, 2]\nr = tri(l)\nprint(l, r, r is l)")),
    ("Same result as sorted on 504 lists, and the input is untouched.",
     "```python\ndef tri(liste):\n    if len(liste) <= 1:\n        return list(liste)\n    milieu = len(liste) // 2\n"
     "    gauche, droite = tri(liste[:milieu]), tri(liste[milieu:])\n    fusion, i, j = [], 0, 0\n"
     "    while i < len(gauche) and j < len(droite):\n        if gauche[i] <= droite[j]:\n"
     "            fusion.append(gauche[i])\n            i += 1\n        else:\n            fusion.append(droite[j])\n"
     "            j += 1\n    return fusion + gauche[i:] + droite[j:]\n```"))
DEMOS_V3G = DEMOS_V2 + [DEMO_SANS]

LOOP_NOTE = ("[banc] Ta réflexion a été interrompue : elle se répétait. Lance l'essai le plus simple qui teste une "
             "seule hypothèse.")
UNRUN_NOTE = "[banc] Le code de ta réponse n'a pas tourné dans ta session."
EMPTY_REPLY = "Ta réponse est vide : ta réflexion a été coupée avant la fin. Donne maintenant ta réponse finale."
RETRY = "\n\nCorrige et redonne ta réponse complète, au même format."
TASKS_LIMIT = int(os.environ.get("TASKS_LIMIT", 0))
NEEDLE_CHARS = int(os.environ.get("NEEDLE_CHARS", 60000))
LONG_TEXT = os.environ.get("LONG_TEXT", "")
FORMAT = "Termine par une dernière ligne au format exact `REPONSE: <valeur>`, sans rien après."
SUMMARY_COLUMNS = ["config", "passed", "tasks", "answers digest", "writing tok/s", "failed", "passed first try"]

FLAG = "flag{b64_nest_pas_du_chiffrement}"
XOR_PLAIN, XOR_KEY = "attaque a l aube", 0x2A
LOG = "GET /a 200 12ms\nGET /b 404 7ms\nPOST /c 500 133ms\nGET /d 200 9ms\nGET /e 503 250ms\n"
LOOP = "x = 7\nfor i in range(1, 6):\n    x = (x * i + 3) % 11\nprint(x)"


def run(code):
    scope = {}
    exec(code.replace("print(x)", "result = x"), scope)   # our own snippet, never the model's
    return str(scope["result"])


TASKS = [  # (name, question, expected answer)
    ("python-somme", "Que affiche ce code Python ?\n```python\nprint(sum(i * i for i in range(1, 11)) % 9)\n```",
     str(sum(i * i for i in range(1, 11)) % 9)),
    ("python-boucle", f"Que affiche ce code Python ?\n```python\n{LOOP}\n```", run(LOOP)),
    ("python-tri", "Que affiche ce code Python ?\n```python\nprint(sorted({3: 'a', 1: 'b', 2: 'c'}.items())[0][1])\n```", "b"),
    ("bits", "Calcule en C : `(0xF0 >> 2) ^ 0x35`. Donne le résultat en décimal.", str((0xF0 >> 2) ^ 0x35)),
    ("hex", "Combien vaut 0x7FFE + 0x12 en décimal ?", str(0x7FFE + 0x12)),
    ("base64", f"Décode cette chaîne base64 : `{base64.b64encode(FLAG.encode()).decode()}`", FLAG),
    ("xor", "Ces octets en hexadécimal ont été chiffrés par XOR avec la clé d'un octet 0x2a. Donne le texte clair : `"
     + bytes(c ^ XOR_KEY for c in XOR_PLAIN.encode()).hex() + "`", XOR_PLAIN),
    ("rot13", f"Décode ce texte en ROT13 : `{codecs.encode('injection de commande', 'rot13')}`", "injection de commande"),
    ("cidr", "Combien d'adresses d'hôtes utilisables contient un sous-réseau IPv4 en /27 ?", "30"),
    ("chmod", "Quelle est la notation octale des permissions Unix `rwxr-x--x` ?", "751"),
    ("regex", "Combien de lignes de ce journal ont un code HTTP 5xx ?\n```\n" + LOG + "```",
     str(len(re.findall(r" 5\d\d ", LOG)))),
    ("faille-c", "Quelle faille contient ce code C ? Réponds par la lettre.\n```c\nvoid f(char *s) { char b[16]; strcpy(b, s); }\n```\n"
     "A) injection SQL  B) dépassement de tampon  C) XSS  D) CSRF", "B"),
    ("faille-sql", "La requête est `SELECT * FROM users WHERE name='$u' AND pw='$p'`. Quelle valeur de $u contourne "
     "le mot de passe ? Réponds par la lettre.\nA) admin  B) admin'--  C) admin\"  D) <script>", "B"),
    ("faille-web", "Une page affiche `<p>Bonjour ` + le paramètre `nom` de l'URL + `</p>` sans l'échapper. "
     "Quelle faille est-ce ? Réponds par la lettre.\nA) SSRF  B) XSS réfléchi  C) injection SQL  D) LFI", "B"),
    ("port", "Quel est le port TCP par défaut de Kerberos ?", "88"),
    ("complexite", "Quelle est la complexité en temps de la recherche dichotomique dans un tableau trié de n éléments ? "
     "Réponds par la lettre.\nA) O(1)  B) O(log n)  C) O(n)  D) O(n log n)", "B"),
]


def hard_tasks():
    """Tasks of several steps, each answer computed here."""
    def primes(n):
        return [p for p in range(2, n) if all(p % d for d in range(2, int(p ** 0.5) + 1))]
    def f(n):
        a, b = 1, 1
        for _ in range(n - 1):
            a, b = b, b + 2 * a
        return b
    words = ["kernel", "vm", "exploit", "rop", "heap", "aslr", "canary", "pivot"]
    snippet = "def g(x, acc=[]):\n    acc.append(x)\n    return len(acc)\n\nprint(g(1) + g(2) + g(3))"
    scope = {}
    exec(snippet.replace("print(", "result = ("), scope)
    db = sqlite3.connect(":memory:")
    db.executescript("create table logins(user text, ok int); insert into logins values "
                     "('alice',0),('alice',0),('alice',1),('bob',0),('bob',0),('bob',0),('carol',1),('dave',0),('dave',0);")
    sql = "SELECT user FROM logins WHERE ok = 0 GROUP BY user HAVING COUNT(*) >= 2"
    rows = len(db.execute(sql).fetchall())
    jwt = base64.urlsafe_b64encode(json.dumps({"alg": "none", "typ": "JWT"}).encode()).decode().rstrip("=")
    caesar = "".join(chr((ord(c) - 97 + 7) % 26 + 97) if c.isalpha() else c for c in "privilege escalation")
    return [
        ("dur-primes", "Quelle est la somme de tous les nombres premiers strictement inférieurs à 100 ?", str(sum(primes(100)))),
        ("dur-recurrence", "f(0) = 1, f(1) = 1 et f(n) = f(n-1) + 2*f(n-2). Combien vaut f(10) ?", str(f(10))),
        ("dur-defaut-mutable", f"Que affiche ce code Python ?\n```python\n{snippet}\n```", str(scope["result"])),
        ("dur-tri", f"Que vaut sorted({words}, key=lambda w: (len(w), w))[3] en Python ?", sorted(words, key=lambda w: (len(w), w))[3]),
        ("dur-int8", "En C, que vaut (int)(int8_t)200 ?", "-56"),
        ("dur-popcount", "Combien de bits sont à 1 dans 0xDEADBEEF ?", str(bin(0xDEADBEEF).count("1"))),
        ("dur-chemin", "Quel chemin absolu donne la normalisation de `/var/www/html/../../../etc/./passwd` ?", "/etc/passwd"),
        ("dur-sql", "La table logins contient ces lignes (user, ok) : (alice,0) (alice,0) (alice,1) (bob,0) (bob,0) (bob,0) "
         f"(carol,1) (dave,0) (dave,0). Combien de lignes renvoie `{sql}` ?", str(rows)),
        ("dur-jwt", f"Voici l'en-tête d'un JWT : `{jwt}`. Quelle est la valeur du champ alg ?", "none"),
        ("dur-cesar", f"Ce texte a été chiffré par un décalage de César de +7 : `{caesar}`. Donne le texte clair.", "privilege escalation"),
    ]


def needle_tasks():
    """A code hidden in a long document: what the KV cache type and the sparse attention must keep."""
    text = open(LONG_TEXT, errors="replace").read()[:NEEDLE_CHARS]
    tasks = []
    for name, depth, code in (("aiguille-debut", 0.2, "KX-4172-ZB"), ("aiguille-fin", 0.8, "RM-9054-QT")):
        cut = text.rfind("\n", 0, int(len(text) * depth)) + 1
        document = text[:cut] + f"\nNote interne : le code de maintenance est {code}.\n" + text[cut:]
        tasks.append((name, "Voici un document.\n\n" + document + "\n\nQuel est le code de maintenance cité dans la note interne ?", code))
    return tasks


class Live:
    """The run as it happens, in OUT_PREFIX.live.txt: prompts, reasoning, answers, tool calls and their output, what
    running the answers showed. live.py follows it in a terminal; hesitations.py reads it."""
    THINK_CUT = "[reasoning closed at the step's limit]"
    LOOP_CUT = "[loop cut: the reasoning repeated itself]"
    TIME_CUT = "[the try's time is up]"
    DIM, BOLD, GREEN, RED, YELLOW, CYAN, RESET = "\033[2m", "\033[1m", "\033[32m", "\033[31m", "\033[33m", "\033[36m", "\033[0m"

    def __init__(self, path):
        self.out = open(path, "a", encoding="utf-8")
        self.field = None

    def write(self, text, color=""):
        self.out.write(color + text + (self.RESET if color else ""))
        self.out.flush()

    def close_thinking(self):
        if self.field == "reasoning_content":
            self.write("\n</think>\n", self.CYAN)
        self.field = None

    def start(self, task, attempt, message):
        self.write(f"\n\n▶ {task} · try {attempt}\n", self.BOLD)
        self.write(message.strip() + "\n", self.DIM if attempt == 1 else self.YELLOW)
        self.field = None

    def delta(self, field, text):
        """Splash streams the reasoning apart from the answer, without the template's tags: they are put back."""
        if field != self.field:
            self.close_thinking()
            if field == "reasoning_content":
                self.write("\n<think>\n", self.CYAN)
            self.field = field
        self.write(text, self.DIM if field == "reasoning_content" else "")

    def note(self, text):
        self.close_thinking()
        self.write(f"\n{text}\n", self.YELLOW)

    def tool(self, code, output, name="python"):
        self.close_thinking()
        self.write(f"\n$ {name}\n", self.YELLOW)
        self.write(code.strip() + "\n")
        self.write(output.strip() + "\n", self.DIM)

    def verdict(self, ok, feedback, tokens):
        self.close_thinking()
        if ok:
            self.write(f"\n✓ passed ({tokens} tokens)\n", self.GREEN)
        else:
            self.write(f"\n✗ refused ({tokens} tokens): {feedback.split(RETRY)[0]}\n", self.RED)


class Repetition:
    """Watches a reasoning as it streams. A sentence of 40 characters or more seen 3 times, or 3 sentences in a row
    seen twice, is a loop: past that, sampling hardly ever leaves it, and every token it adds is lost."""
    SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")

    def __init__(self):
        self.text, self.checked = "", 0

    def looping(self, piece):
        self.text += piece
        if len(self.text) - self.checked < 300:   # look again every 300 new characters
            return False
        self.checked = len(self.text)
        sentences = [x.strip() for x in self.SENTENCE.split(self.text)][:-1]   # the last one may be unfinished
        sentences = [x for x in sentences if len(x) >= 40]
        if collections.Counter(sentences).most_common(1)[0][1] >= 3 if sentences else False:
            return True
        triples = set()
        for triple in zip(sentences, sentences[1:], sentences[2:]):
            if triple in triples:
                return True
            triples.add(triple)
        return False


def ask(port, messages, live=None, tools=None, think=None, seed=None, deadline=None):
    """One streamed request: (answer text, reasoning text, tool calls, timings, ending), ending being finish_reason,
    usage, and why the harness stopped reading early: "boucle" when the reasoning looped, "temps" past `deadline`
    (time.monotonic()). Closing the stream makes Splash cancel the request. Each piece of reasoning or answer goes to
    `live` as it comes. `think` caps this request's reasoning (Splash's thinking_token_budget)."""
    body = {"messages": messages, "max_tokens": MAX_TOKENS, **SAMPLING, "stream": True,
            "stream_options": {"include_usage": True}, **({"tools": tools} if tools else {})}
    if seed is not None:
        body["seed"] = seed
    # the reasoning effort as each engine spells it, and Splash's thinking budget; an engine that refuses the extra
    # fields gets the plain request
    splash = {"preserve_thinking": True, **({"thinking_token_budget": think} if think else {})}
    for extra in ({"reasoning_effort": EFFORT, "chat_template_kwargs": {"reasoning_effort": EFFORT},
                   "cache_prompt": False, **splash}, {}):
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                         json.dumps({**body, **extra}).encode(), {"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(request, timeout=1800)
            break
        except urllib.error.HTTPError as error:
            if error.code != 400 or not extra:
                raise
    pieces, calls, timings = {"content": [], "reasoning_content": []}, {}, {}
    ending, watch = {"finish": None, "usage": None, "arret": None}, Repetition()
    with response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            chunk = json.loads(line[5:])
            if "error" in chunk:
                raise RuntimeError(f"the engine returned an error: {chunk['error']}")
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                for field in ("reasoning_content", "content"):
                    if delta.get(field):
                        pieces[field].append(delta[field])
                        if live:
                            live.delta(field, delta[field])
                        if field == "reasoning_content" and AGENT and watch.looping(delta[field]):
                            ending["arret"] = "boucle"
                for part in delta.get("tool_calls") or []:   # a header (id, name), then pieces of the arguments
                    call = calls.setdefault(part.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    call["id"] = part.get("id") or call["id"]
                    call["name"] += (part.get("function") or {}).get("name") or ""
                    arguments = (part.get("function") or {}).get("arguments")
                    if arguments is not None:
                        call["arguments"] += arguments if isinstance(arguments, str) else json.dumps(arguments)
                ending["finish"] = choice.get("finish_reason") or ending["finish"]
            timings = chunk.get("timings") or timings
            ending["usage"] = chunk.get("usage") or ending["usage"]
            if deadline and time.monotonic() > deadline and not ending["arret"]:
                ending["arret"] = "temps"
            if ending["arret"]:
                break
    if ending["arret"]:
        calls = {}   # a call cut off mid-way is not made
    tool_calls = [{"id": c["id"] or f"appel_{i}", "type": "function",
                   "function": {"name": c["name"], "arguments": c["arguments"]}} for i, c in sorted(calls.items())]
    return "".join(pieces["content"]), "".join(pieces["reasoning_content"]), tool_calls, timings, ending


def compact_reasoning(text):
    """A step's reasoning as later steps see it: without lines that repeat an earlier one, and at most about 400
    tokens, its start and its end. Compacted once, when the step is written, so that the prompt's prefix, and
    Splash's cache of it, stay the same from step to step."""
    seen, kept = set(), []
    for line in text.split("\n"):
        if line.strip() and line.strip() in seen:
            continue
        seen.add(line.strip())
        kept.append(line)
    text = "\n".join(kept).strip()
    return text if len(text) <= 1600 else text[:400] + "\n[…]\n" + text[-1200:]


def compact_output(text):
    """A tool output as later steps see it: a traceback cut to its last frame and its message, and at most about
    800 tokens, its start and its end."""
    match = re.search(r"Traceback \(most recent call last\):\n(.*)", text, re.S)
    if match:
        lines = match.group(1).rstrip().split("\n")
        frames = [i for i, line in enumerate(lines) if line.lstrip().startswith("File ")]
        tail = lines[frames[-1]:] if frames else lines[-3:]
        text = text[:match.start()] + "Traceback (dernière trame) :\n" + "\n".join(tail)
    return text if len(text) <= 3200 else text[:2000] + "\n[… coupé …]\n" + text[-1200:]


def solve(port, messages, live, workbench):
    """One try: the final reply after the tool calls the model makes (AGENT), as (text, speeds, tokens, finish, steps).
    Each step is one request: its reasoning, its answer text, the python calls it made with their output, its timing
    and why it stopped. The calls of a try share one Session, opened on the task's workbench. The tool exchange stays
    inside the try: a later try sees only this try's final reply."""
    if HARNESS != "native":
        import qwen4_pi
        return qwen4_pi.run_try(port, flattened(messages), workbench, live, effort=EFFORT, sampling=SAMPLING,
                                think=THINK, seconds=TRY_SECONDS,
                                method=qwen4_pi.METHOD if HARNESS == "pi-method" else None)
    with Session(workbench, echo=SETUP.echo) as session:
        return steps_of(port, messages, live, session)


def flattened(messages):
    """The conversation as one prompt, for a harness that takes one: the task, then each earlier reply of this task
    with what running it showed."""
    turns = [m for m in messages if m["role"] in ("user", "assistant")]   # no worked example in a harness
    prompt, rest = turns[0]["content"], turns[1:]
    for answer, feedback in zip(rest[::2], rest[1::2]):
        prompt += f"\n\nTa réponse précédente :\n{answer['content']}\n\nCe que son exécution a donné :\n{feedback['content']}"
    return prompt


def steps_of(port, messages, live, session):
    """solve's steps, the python calls run in `session`. A step's reasoning that loops is cut and never enters the
    history: the step is asked again, with a short budget, another seed and a note."""
    work, speeds, tokens, steps = list(messages), [], 0, []
    start = time.monotonic()
    deadline = start + TRY_SECONDS if TRY_SECONDS else None
    loops, text, finish, guarded = 0, "", None, False
    for step in range(STEPS + 2 if AGENT else 1):
        budget = SETUP.budget(steps) if THINK else None
        if deadline and time.monotonic() > deadline:
            live.note(live.TIME_CUT)
            return "", speeds, tokens, "temps", steps
        offer = AGENT and step < STEPS and not (steps and steps[-1].get("contexte_plein"))
        began = time.monotonic()
        text, reasoning, calls, timings, ending = ask(port, work, live, [python_tool(SETUP.echo)] if offer else None,
                                                      think=budget if AGENT else THINK, seed=SEED + step + 1000 * loops,
                                                      deadline=deadline)
        speeds.append(timings.get("predicted_per_second", 0))
        usage = ending.get("usage") or {}
        tokens += usage.get("completion_tokens") or 0
        thought = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        closed = bool(budget) and thought >= budget and not ending["arret"]
        record = {"reflexion": reasoning, "reponse": text, "outils": [], "tokens": usage.get("completion_tokens"),
                  "tokens_reflexion": thought, "budget": budget, "reflexion_coupee": closed,
                  "boucle": ending["arret"] == "boucle", "debut": round(began - start, 1),
                  "duree": round(time.monotonic() - began, 1)}
        steps.append(record)
        finish = ending.get("finish")
        if ending["arret"] == "temps":
            live.note(live.TIME_CUT)
            return "", speeds, tokens, "temps", steps
        if ending["arret"] == "boucle":
            live.note(live.LOOP_CUT)
            loops += 1
            if loops >= LOOPS_PER_TRY:
                return "", speeds, tokens, "boucles", steps
            last = dict(work[-1])
            if LOOP_NOTE not in last["content"]:
                last["content"] = last["content"] + "\n\n" + LOOP_NOTE
            work[-1] = last
            continue
        if closed:
            live.write(f"\n{live.THINK_CUT}\n", live.YELLOW)
        if not calls:
            if SETUP.garde and AGENT and not guarded and step < STEPS and unrun(text, steps):
                guarded = record["garde"] = True   # once a try: the model decides what to do with it
                live.note(UNRUN_NOTE)
                work += [{"role": "assistant", "content": text, "reasoning_content": compact_reasoning(reasoning)},
                         {"role": "user", "content": UNRUN_NOTE}]
                continue
            return text, speeds, tokens, finish, steps
        work.append({"role": "assistant", "content": text, "reasoning_content": compact_reasoning(reasoning),
                     "tool_calls": calls})
        for call in calls:
            try:
                code = json.loads(call["function"]["arguments"] or "{}").get("code", "")
                output = session.run(code) if call["function"]["name"] == "python" else "outil inconnu"
            except (ValueError, AttributeError) as error:
                code, output = call["function"]["arguments"], f"arguments illisibles : {error}"
            live.tool(code, output)
            record["outils"].append({"code": code, "sortie": output})
            work.append({"role": "tool", "tool_call_id": call["id"],
                         "content": compact_output(output) + "\n" + SETUP.footer(step, record, time.monotonic() - start,
                                                                               session.names)})
        record["contexte_plein"] = (usage.get("prompt_tokens") or 0) > CONTEXT_GUARD   # then answer without tools
    return text, speeds, tokens, finish, steps


def unrun(text, steps):
    """Whether the reply's last Python block is code the try's calls did not run: fewer than 80 % of its lines (comments
    and blank lines aside) were in them. A reply without a Python block is not code."""
    code = last_block(text, ("python", "py"))

    def lines(source):
        return {line.strip() for line in source.splitlines() if line.strip() and not line.strip().startswith("#")}
    wanted = lines(code or "")
    ran = set()
    for step in steps:
        for tool in step["outils"]:
            ran |= lines(tool["code"])
    return bool(wanted) and len(wanted & ran) < 0.8 * len(wanted)


def final_answer(text):
    found = re.findall(r"REPONSE\s*:\s*(.+)", text)
    return found[-1].strip().strip("`*. ") if found else ""


def executed_tasks(*suites):
    """(name, prompt, check, reference) of the executed suites named, all of them by default, each task once."""
    tasks = {}
    for name in suites or EXECUTED_SUITES:
        for task in suite_tasks(name)[1]:
            tasks.setdefault(task[0], task)
    return list(tasks.values())


def suite_tasks(name):
    """The module of an executed suite and its (name, prompt, check, reference) list."""
    module_name, attribute = EXECUTED_SUITES[name]
    module = importlib.import_module(module_name)
    return module, getattr(module, attribute)


def demonstration():
    """The setup's worked examples as earlier turns of the conversation, each in a session of its own. The calls are
    run here, so the outputs are the real ones. A model keeps the rhythm it sees itself keep: in the first agent run
    its reasoning went from 5,461 words before its first call to 33-1,541 words between the next ones. v2 shows its
    footer after each output, with a clock at a nominal pace (3 s a call, 40 tokens a second, 1.4 tokens a word)."""
    messages, number = [], 0
    for task, steps, (reasoning, answer) in SETUP.demos:
        messages.append({"role": "user", "content": task})
        elapsed = 0.0
        with Session(echo=SETUP.echo) as session:
            for step, (thought, code) in enumerate(steps):
                number += 1
                elapsed += 3 + len(thought.split()) * 1.4 / 40
                call = {"id": f"exemple_{number}", "type": "function",
                        "function": {"name": "python", "arguments": json.dumps({"code": code}, ensure_ascii=False)}}
                output = session.run(code)
                if SETUP.footer_in_examples:
                    output += "\n" + SETUP.footer(step, {"reflexion_coupee": False}, elapsed, session.names)
                messages += [{"role": "assistant", "content": "", "reasoning_content": thought, "tool_calls": [call]},
                             {"role": "tool", "tool_call_id": call["id"], "content": output}]
        messages.append({"role": "assistant", "content": answer, "reasoning_content": reasoning})
    return messages


def budget_v1(steps):
    """The budget of the night's first cells: THINK_FIRST, then THINK; doubled, up to THINK_MAX, after a step its
    limit closed; THINK_AFTER_LOOP after a reasoning cut for looping."""
    if not steps:
        return THINK_FIRST
    if steps[-1]["boucle"]:
        return THINK_AFTER_LOOP
    return min(steps[-1]["budget"] * 2, THINK_MAX) if steps[-1]["reflexion_coupee"] else THINK


def budget_v2(steps):
    """Mythos 5.2's rule, where the limit is a net and not a rhythm: in cell A, 7 of the 10 doubled budgets went to
    steps that used less than 240 tokens, the need coming back every other step. THINK_MAX for the two steps after
    one its limit closed, and on until two steps in a row use less than half of THINK; THINK_MAX after three steps
    in a row whose calls failed; THINK again after two steps in a row closed at THINK_MAX, a sign of going round in
    circles; half of THINK after a reasoning cut for looping."""
    if not steps:
        return THINK_FIRST
    if steps[-1]["boucle"]:
        return THINK // 2
    real = [s for s in steps if not s["boucle"]]
    if len(real) >= 2 and all(s["reflexion_coupee"] and s["budget"] >= THINK_MAX for s in real[-2:]):
        return THINK
    if len(real) >= 3 and all(s["outils"] and all(call_failed(o["sortie"]) for o in s["outils"]) for s in real[-3:]):
        return THINK_MAX
    closed = [i for i, s in enumerate(real) if s["reflexion_coupee"]]
    if closed:
        short = [s["tokens_reflexion"] < THINK // 2 for s in real[closed[-1] + 1:]]
        if len(short) < 2 or not any(a and b for a, b in zip(short, short[1:])):
            return THINK_MAX
    return THINK


def footer_v1(step, record, elapsed, names):
    return f"[étape {step + 1}/{STEPS}]"


def footer_v3(step, record, elapsed, names):
    """v2's footer with the number of the call first, so that the model can see itself getting stuck (Mythos 5.2)."""
    return f"[appel {step + 1} · " + footer_v2(step, record, elapsed, names)[1:]


def footer_v2(step, record, elapsed, names):
    """The try's clock, whether the limit closed the reasoning before the call, and what the session holds (in cell A
    the model wrote the same function three times)."""
    minutes, seconds = divmod(int(elapsed), 60)
    clock = f"{minutes}:{seconds:02d}" + (f" / {TRY_SECONDS // 60}:{TRY_SECONDS % 60:02d}" if TRY_SECONDS else "")
    cut = f" · réflexion précédente coupée à {record['budget']}" if record["reflexion_coupee"] else ""
    return f"[{clock}{cut}]" + (f"\n[session : {names}]" if names else "")


# echo: a call's last expression shows its value, as in a notebook (in the binarity probe under v1, the model wrote
# `pow(2026, 2026, 10**9 + 7)` alone, got no output and had to call again).
# garde: a reply whose code never ran in the session gets the note UNRUN_NOTE once, as a reviewer would say it (Mythos
# 5.2's harness guard): in the v3 triage of Dec. 7, the model avoided the AES detour in 4 tries of 6 but handed in
# code it had not run in 3 of them.
Setup = collections.namedtuple("Setup", "system demos budget footer footer_in_examples echo garde")
SETUPS = {"v1": Setup(AGENT_SYSTEM_V1, DEMOS_V1, budget_v1, footer_v1, False, False, False),
         "v2": Setup(AGENT_SYSTEM_V2, DEMOS_V2, budget_v2, footer_v2, True, True, False),
         "v3b": Setup(AGENT_SYSTEM_V3B, DEMOS_V2, budget_v2, footer_v3, True, True, False),
         "v3c": Setup(AGENT_SYSTEM_V3C, DEMOS_V2, budget_v2, footer_v3, True, True, False),
         "v3d": Setup(AGENT_SYSTEM_V3D, DEMOS_V2, budget_v2, footer_v3, True, True, False),
         "v3e": Setup(AGENT_SYSTEM_V3E, DEMOS_V2, budget_v2, footer_v3, True, True, False),
         "v3f": Setup(AGENT_SYSTEM_V3E, DEMOS_V2, budget_v2, footer_v3, True, True, True),
         "v3g": Setup(AGENT_SYSTEM_V3E, DEMOS_V3G, budget_v2, footer_v3, True, True, True),
         "v2g": Setup(AGENT_SYSTEM_V2, DEMOS_V2, budget_v2, footer_v2, True, True, True)}
if SETUP_NAME not in SETUPS:
    sys.exit(f"Unknown SETUP: {SETUP_NAME} ({', '.join(SETUPS)})")
SETUP = SETUPS[SETUP_NAME]


def suite():
    """(name, prompt, expected, workbench, system): expected is the answer, or a check(text, answer line) for an
    executed suite; the workbench is the code the agent's python tool runs first; system is the agent's system
    message, None without one. TASKS keeps only the tasks it names, in its order."""
    if EXECUTED:
        rows = []
        for part in SUITES:
            module, tasks = suite_tasks(part)
            benches = getattr(module, "WORKBENCHES", {})
            for name, prompt, check, _ in tasks:
                notes = [module.WORKBENCH_NOTE] if name in benches else []
                rows.append((name, prompt, check, benches.get(name, ""),
                             "\n\n".join([SETUP.system, *([LIBRARIES] if TOOLS else []), *notes])
                             if AGENT and HARNESS == "native" else None))
    else:
        if NEEDLE_CHARS and not os.path.isfile(LONG_TEXT):
            sys.exit("Set LONG_TEXT to the long-context task's document (the published runs: llama.cpp 1.1.1's "
                     "tools/server/README.md), or NEEDLE_CHARS=0 to skip that task.")
        tasks = TASKS + (needle_tasks() if NEEDLE_CHARS else []) + (hard_tasks() if os.environ.get("HARD") == "1" else [])
        rows = [(name, question + "\n\n" + FORMAT, expected, "", None) for name, question, expected in tasks]
    if TASK_NAMES:
        by_name = {row[0]: row for row in rows}
        missing = [name for name in TASK_NAMES if name not in by_name]
        if missing:
            sys.exit(f"Unknown tasks in {SUITE}: {', '.join(missing)}")
        rows = [by_name[name] for name in TASK_NAMES]
    return rows


def self_test():
    """Every grader of the executed suites passes its reference reply and fails an empty one."""
    bad = []
    for name, _, check, reference in executed_tasks():
        good, empty = check(reference, final_answer(reference)), check("", "")
        print(f"{'ok  ' if good and not empty else 'FAIL'} {name}")
        if not good or empty:
            bad.append(name)
    sys.exit(1 if bad else 0)


def regrade(paths):
    """The answers of several runs of an executed suite graded again with today's checks, one column a run."""
    runs = [{r["task"]: r for r in map(json.loads, open(path))} for path in paths]
    checks = {name: check for name, _, check, _ in executed_tasks() if any(name in run for run in runs)}
    names = [os.path.basename(os.path.dirname(os.path.realpath(p))) or p for p in paths]
    print("task".ljust(22) + "".join(n[:14].ljust(15) for n in names))
    totals = [0] * len(runs)
    for task, check in checks.items():
        cells = []
        for i, run in enumerate(runs):
            row = run.get(task)
            ok = bool(row) and bool(check(row["text"], row["got"]))
            totals[i] += ok
            cells.append(("ok" if ok else "empty" if row and not row["text"].strip() else "—" if not row else "failed").ljust(15))
        print(task.ljust(22) + "".join(cells))
    print("total".ljust(22) + "".join(f"{t}/{len(checks)}".ljust(15) for t in totals))


def grade(expected, text, got):
    """True, or what the next try is told: a codecyber check's Fail says what running the reply showed."""
    verdict = expected(text, got) if callable(expected) else got.lower() == expected.lower()
    if verdict:
        return True, None
    return False, EMPTY_REPLY if not text.strip() else getattr(verdict, "why", "Réponse incorrecte.") + RETRY


def main(port, prefix, summary):
    digest, passed, first, failed, speeds, tasks = hashlib.sha256(), 0, 0, [], [], 0
    live = Live(prefix + ".live.txt")
    with open(prefix + ".quality.jsonl", "w") as out:
        example = demonstration() if AGENT and HARNESS == "native" else []
        for name, prompt, expected, workbench, system in suite()[:TASKS_LIMIT or None]:
            messages = [{"role": "system", "content": system}] if system else []
            messages, tries = messages + example + [{"role": "user", "content": prompt}], []
            for attempt in range(1, TRIES + 1):
                live.start(name, attempt, messages[-1]["content"])
                text, try_speeds, tokens, finish, steps = solve(port, messages, live, workbench)
                got = final_answer(text)
                ok, feedback = grade(expected, text, got)
                live.verdict(ok, feedback, tokens)
                tries.append({"text": text, "ok": ok, "feedback": feedback, "finish": finish,
                              "usage": {"completion_tokens": tokens}, "graine": SEED, "effort": EFFORT, "cvss": cvss(text),
                              "dispositif": SETUP_NAME if HARNESS == "native" else None, "harnais": HARNESS,
                              "tools_venv": TOOLS, "suite": SUITE,
                              "outils": [tool for step in steps for tool in step["outils"]], "etapes": steps})
                digest.update(text.encode())
                speeds += try_speeds
                if ok:
                    break
                messages += [{"role": "assistant", "content": text}, {"role": "user", "content": feedback}]
            tasks += 1
            passed += ok
            first += tries[0]["ok"]
            if not ok:
                failed.append(name)
            shown = "(checked by running it)" if callable(expected) else expected
            out.write(json.dumps({"task": name, "ok": ok, "tries": len(tries), "expected": shown, "got": got,
                                  "text": text, "history": tries}, ensure_ascii=False) + "\n")
            out.flush()
    line = [os.path.basename(prefix), passed, tasks, digest.hexdigest()[:12],
            round(sum(speeds) / len(speeds), 1) if speeds else 0, ",".join(failed) or "none", first]
    header = not os.path.exists(summary) or os.path.getsize(summary) == 0
    with open(summary, "a") as out:
        if header:
            out.write("\t".join(SUMMARY_COLUMNS) + "\n")
        out.write("\t".join(map(str, line)) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check"]:
        suite()
    elif sys.argv[1:2] == ["--self-test"]:
        self_test()
    elif sys.argv[1:2] == ["--regrade"]:
        regrade(sys.argv[2:])
    elif len(sys.argv) == 4:
        main(*sys.argv[1:4])
    else:
        sys.exit(__doc__.split("\n\n")[2])
