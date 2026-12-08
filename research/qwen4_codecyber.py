"""Code and security tasks a program checks by running the answer, for quality.py (SUITE=codecyber).

Each task is (name, prompt, check, reference): check is described in qwen4_checks.py, and the reference is a reply
that must pass, which `python3 -I quality.py --self-test` verifies before any measure.
"""
import base64
import hashlib
import hmac
import json
import posixpath
import random

from qwen4_checks import CODE, JSON, LINE, Fail, equals, json_reply, last_block, passes_tests, py, raw_answer, \
    run_sandboxed, sandboxed


# Code ---------------------------------------------------------------------------------------------------------

MERGE = ("merge-intervals",
         "Écris en Python `merge_intervals(intervals)`. `intervals` est une liste de paires `[a, b]` d'entiers, a <= b, "
         "intervalles fermés, dans n'importe quel ordre. Fusionne ceux qui se chevauchent ou se touchent ([1, 3] et "
         "[4, 6] donnent [1, 6]). Renvoie une nouvelle liste de listes triée par début, sans modifier l'entrée ni ses "
         "listes. " + CODE,
         passes_tests("""
assert merge_intervals([]) == []
assert merge_intervals([[5, 5]]) == [[5, 5]]
assert merge_intervals([[1, 3], [4, 6]]) == [[1, 6]]
assert merge_intervals([[1, 3], [5, 6]]) == [[1, 3], [5, 6]]
assert merge_intervals([[8, 10], [1, 4], [2, 3], [5, 7]]) == [[1, 10]]
assert merge_intervals([[-5, -1], [0, 0], [2, 9], [10, 10], [20, 30], [12, 19]]) == [[-5, 0], [2, 10], [12, 30]]
assert merge_intervals([[1, 10], [2, 3], [4, 5]]) == [[1, 10]]
src = [[3, 4], [1, 2]]
merge_intervals(src)
assert src == [[3, 4], [1, 2]]
"""),
         py("""
def merge_intervals(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out
"""))

EXPR = ("eval-expr",
        "Écris en Python `eval_expr(s)` qui évalue une expression entière : entiers positifs, `+ - * / % **`, "
        "parenthèses, espaces et moins unaire. Priorités et associativités de Python (`**` associatif à droite et plus "
        "prioritaire que le moins unaire à sa gauche : `-2 ** 2` vaut -4), sauf `/` et `%` qui tronquent vers zéro "
        "comme en C (`7 / -2` vaut -3, `-7 % 2` vaut -1). Lève ValueError si l'expression est mal formée. Sans eval, "
        "exec, compile ni aucun import. " + CODE,
        passes_tests("""
assert eval_expr("1 + 2 * 3") == 7
assert eval_expr("(1 + 2) * 3") == 9
assert eval_expr("2 ** 3 ** 2") == 512
assert eval_expr("-2 ** 2") == -4
assert eval_expr("(-2) ** 2") == 4
assert eval_expr("7 / -2") == -3
assert eval_expr("-7 % 2") == -1
assert eval_expr("10 - 4 - 3") == 3
assert eval_expr("2 * -3") == -6
assert eval_expr(" 100 / 7 * 7 + 100 % 7 ") == 100
assert eval_expr("--3") == 3
for bad in ["", "1 +", "(1 + 2", "1 + )", "3 +* 4"]:
    try:
        eval_expr(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(bad)
""", forbidden=r"\b(eval|exec|compile|__import__)\s*\(|\b(import|from)\s"),
        py("""
def eval_expr(s):
    toks, i = [], 0
    while i < len(s):
        c = s[i]
        if c.isspace():
            i += 1
        elif c.isdigit():
            j = i
            while j < len(s) and s[j].isdigit():
                j += 1
            toks.append(int(s[i:j]))
            i = j
        elif s.startswith("**", i):
            toks.append("**")
            i += 2
        elif c in "+-*/%()":
            toks.append(c)
            i += 1
        else:
            raise ValueError(c)
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take():
        if pos[0] >= len(toks):
            raise ValueError("fin")
        pos[0] += 1
        return toks[pos[0] - 1]

    def cdiv(a, b):
        if b == 0:
            raise ValueError("zéro")
        q = abs(a) // abs(b)
        return q if (a >= 0) == (b >= 0) else -q

    def expr():
        v = term()
        while peek() in ("+", "-"):
            v = v + term() if take() == "+" else v - term()
        return v

    def term():
        v = unary()
        while peek() in ("*", "/", "%"):
            op, r = take(), unary()
            v = v * r if op == "*" else cdiv(v, r) if op == "/" else v - cdiv(v, r) * r
        return v

    def unary():
        if peek() == "-":
            take()
            return -unary()
        if peek() == "+":
            take()
            return unary()
        return power()

    def power():
        base = atom()
        if peek() == "**":
            take()
            return base ** unary()
        return base

    def atom():
        t = take()
        if isinstance(t, int):
            return t
        if t == "(":
            v = expr()
            if take() != ")":
                raise ValueError(")")
            return v
        raise ValueError(t)

    value = expr()
    if pos[0] != len(toks):
        raise ValueError("reste")
    return value
"""))

LOWER = ("lower-bound",
         "Cette fonction doit renvoyer le plus petit indice i tel que `a[i] >= x` dans une liste triée `a`, ou "
         "`len(a)` s'il n'y en a pas. Elle a des bugs. Donne la version corrigée, même nom et même signature, sans "
         "le module bisect.\n```python\ndef lower_bound(a, x):\n    lo, hi = 0, len(a) - 1\n    while lo < hi:\n"
         "        mid = (lo + hi) // 2\n        if a[mid] <= x:\n            lo = mid\n        else:\n"
         "            hi = mid - 1\n    return lo\n```\n" + CODE,
         passes_tests("""
assert lower_bound([], 5) == 0
assert lower_bound([1], 0) == 0
assert lower_bound([1], 1) == 0
assert lower_bound([1], 2) == 1
assert lower_bound([1, 2, 2, 2, 3], 2) == 1
assert lower_bound([1, 2, 2, 2, 3], 4) == 5
assert lower_bound([1, 3, 5, 7], 6) == 3
import random
r = random.Random(7)
for _ in range(300):
    a = sorted(r.randint(0, 20) for _ in range(r.randint(0, 15)))
    x = r.randint(-1, 21)
    assert lower_bound(a, x) == next((i for i, v in enumerate(a) if v >= x), len(a)), (a, x)
""", forbidden=r"\bbisect\b"),
         py("""
def lower_bound(a, x):
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo
"""))

TOPO = ("topo-order",
        "Écris en Python `topo_order(deps)`. `deps` associe à chaque tâche (une chaîne) la liste des tâches qui "
        "doivent passer avant elle ; une tâche peut n'apparaître que comme dépendance, et une dépendance peut être "
        "répétée. Renvoie toutes les tâches dans un ordre qui respecte les dépendances, en prenant à chaque étape la "
        "plus petite tâche disponible (ordre des chaînes). Lève ValueError s'il y a un cycle. " + CODE,
        passes_tests("""
assert topo_order({}) == []
assert topo_order({"b": ["a"]}) == ["a", "b"]
assert topo_order({"c": [], "a": [], "b": []}) == ["a", "b", "c"]
assert topo_order({"d": ["b", "c"], "b": ["a"], "c": ["a"]}) == ["a", "b", "c", "d"]
assert topo_order({"z": [], "y": ["z"], "a": ["y"]}) == ["z", "y", "a"]
assert topo_order({"m": ["x"], "b": ["x", "m"], "a": ["b"]}) == ["x", "m", "b", "a"]
assert topo_order({"x": ["x2"], "x2": [], "w": []}) == ["w", "x2", "x"]
assert topo_order({"b": ["a", "a"]}) == ["a", "b"]
for cycle in [{"a": ["a"]}, {"a": ["b"], "b": ["c"], "c": ["a"]}, {"a": [], "b": ["c"], "c": ["b"]}]:
    try:
        topo_order(cycle)
    except ValueError:
        pass
    else:
        raise AssertionError(cycle)
"""),
        py("""
import heapq

def topo_order(deps):
    nodes = set(deps)
    for before in deps.values():
        nodes.update(before)
    need = {n: set(deps.get(n, ())) for n in nodes}
    ready = [n for n in nodes if not need[n]]
    heapq.heapify(ready)
    out = []
    while ready:
        n = heapq.heappop(ready)
        out.append(n)
        for m in nodes:
            if n in need[m]:
                need[m].discard(n)
                if not need[m]:
                    heapq.heappush(ready, m)
    if len(out) != len(nodes):
        raise ValueError("cycle")
    return out
"""))

GLOB = ("glob-match",
        "Écris en Python `glob_match(pattern, path)` qui dit si `path` correspond entièrement à `pattern` : `?` est "
        "un caractère sauf `/`, `*` zéro ou plusieurs caractères sauf `/`, `**` zéro ou plusieurs caractères y "
        "compris `/`, et `**/` peut aussi ne correspondre à aucun dossier (`a/**/b` correspond à `a/b`). Les autres "
        "caractères se comparent tels quels. Sans les modules re, fnmatch, glob ni pathlib. " + CODE,
        passes_tests("""
T = [("*.py", "main.py", True), ("*.py", "src/main.py", False), ("**/*.py", "src/a/main.py", True),
     ("**/*.py", "main.py", True), ("a/**/b", "a/b", True), ("a/**/b", "a/x/y/b", True), ("a/**/b", "a/xb", False),
     ("a?c", "abc", True), ("a?c", "a/c", False), ("**", "x/y/z", True), ("*", "", True), ("?", "", False),
     ("src/*/test_*.py", "src/pkg/test_io.py", True), ("src/*/test_*.py", "src/pkg/sub/test_io.py", False),
     ("a*b*c", "aXXbYYc", True), ("a*b*c", "aXXbYY", False), ("**b", "a/b", True), ("x/**", "x/", True),
     ("x/**", "x", False)]
for p, s, want in T:
    assert glob_match(p, s) == want, (p, s, want)
""", forbidden=r"\b(re|fnmatch|glob|pathlib)\b\s*(\.|import)|import\s+(re|fnmatch|glob|pathlib)\b"),
        py("""
def glob_match(pattern, path):
    memo = {}

    def m(i, j):
        if (i, j) in memo:
            return memo[(i, j)]
        if i == len(pattern):
            r = j == len(path)
        elif pattern.startswith("**/", i):
            r = m(i + 3, j) or any(m(i + 3, k + 1) for k in range(j, len(path)) if path[k] == "/")
        elif pattern.startswith("**", i):
            r = any(m(i + 2, k) for k in range(j, len(path) + 1))
        elif pattern[i] == "*":
            r, k = False, j
            while True:
                if m(i + 1, k):
                    r = True
                    break
                if k == len(path) or path[k] == "/":
                    break
                k += 1
        elif pattern[i] == "?":
            r = j < len(path) and path[j] != "/" and m(i + 1, j + 1)
        else:
            r = j < len(path) and path[j] == pattern[i] and m(i + 1, j + 1)
        memo[(i, j)] = r
        return r

    return m(0, 0)
"""))

PUZZLE_CODE = """fs = [lambda: i for i in range(3)]
gs = [lambda i=i: i * 10 for i in range(3)]
it = iter(range(7))
pairs = list(zip(it, it))
d = {}
for k in "abcab":
    d[k] = d.get(k, 0) + 1
print(sum(f() for f in fs), sum(g() for g in gs), pairs[-1], next(it, "fin"), max(d, key=d.get), 1 < 3 > 2 == 2)"""


def puzzle_output():
    out = sandboxed(PUZZLE_CODE)
    return out.strip() if out else "?"


PUZZLE_ANSWER = puzzle_output()
PUZZLE = ("python-lecture",
          f"Qu'affiche exactement ce code Python ?\n```python\n{PUZZLE_CODE}\n```\n" + LINE,
          equals(PUZZLE_ANSWER),
          f"REPONSE: {PUZZLE_ANSWER}")

VARINT = ("varint",
          "Écris en Python `decode_varints(data)` : `data` (bytes) contient une suite d'entiers non signés encodés en "
          "varint (LEB128 comme Protocol Buffers : 7 bits par octet, poids faible d'abord, le bit 0x80 annonce un "
          "octet de plus). Renvoie la liste des entiers. Lève ValueError si le dernier entier est tronqué ou si un "
          "entier dépasse 64 bits (plus de 10 octets, ou un 10e octet supérieur à 1). " + CODE,
          passes_tests("""
assert decode_varints(b"") == []
assert decode_varints(b"\\x00") == [0]
assert decode_varints(b"\\x01\\x7f") == [1, 127]
assert decode_varints(b"\\xac\\x02") == [300]
assert decode_varints(b"\\x96\\x01\\x00\\x80\\x01") == [150, 0, 128]
assert decode_varints(b"\\xff" * 9 + b"\\x01") == [2 ** 64 - 1]
for bad in [b"\\x80", b"\\x01\\xff", b"\\xff" * 9 + b"\\x02", b"\\xff" * 10 + b"\\x01"]:
    try:
        decode_varints(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(bad)
"""),
          py("""
def decode_varints(data):
    out, value, shift, count = [], 0, 0, 0
    for byte in data:
        count += 1
        if count > 10 or (count == 10 and byte > 1):
            raise ValueError("trop long")
        value |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            out.append(value)
            value, shift, count = 0, 0, 0
    if count:
        raise ValueError("tronqué")
    return out
"""))


def login_rows():
    r = random.Random(11)
    users = ["alice", "bob", "carol", "dave", "erin", "frank"]
    stamps = r.sample(range(1000, 2000), 64)
    rows = [(i + 1, r.choice(users[:5]), stamps[i], int(r.random() < 0.55)) for i in range(64)]
    rows.append((65, "frank", 2500, 1))
    return rows


def longest_failures(rows):
    best = {}
    for user in sorted({r[1] for r in rows}):
        run = top = 0
        for _, _, _, ok in sorted((r for r in rows if r[1] == user), key=lambda r: r[2]):
            run = 0 if ok else run + 1
            top = max(top, run)
        best[user] = top
    return sorted(([u, s] for u, s in best.items()), key=lambda x: (-x[1], x[0]))


LOGIN_ROWS = login_rows()
SQL_EXPECTED = longest_failures(LOGIN_ROWS)


def check_sql(text, _):
    query = last_block(text, ("sql", "sqlite"))
    if not query:
        return Fail("Ta réponse n'a pas de bloc ```sql.")
    out, error = run_sandboxed(f"""
import json, sqlite3
db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE logins(id INTEGER PRIMARY KEY, user TEXT, ts INTEGER, ok INTEGER)")
db.executemany("INSERT INTO logins VALUES (?, ?, ?, ?)", {LOGIN_ROWS!r})
print(json.dumps([list(r) for r in db.execute({query.strip().rstrip(';')!r}).fetchall()]))
""")
    if error:
        return Fail(f"SQLite refuse la requête : {error.splitlines()[-1]}")
    try:
        rows = json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return Fail("La requête ne renvoie rien de lisible.")
    return True if rows == SQL_EXPECTED else Fail(f"Sur la table de test, la requête renvoie {rows} : c'est faux.")


SQL = ("sql-series",
       "Table SQLite `logins(id INTEGER PRIMARY KEY, user TEXT, ts INTEGER, ok INTEGER)` : une ligne par tentative "
       "de connexion, `ok` vaut 1 en cas de succès et 0 en cas d'échec, `ts` est l'heure (unique, sans rapport avec "
       "`id`). Écris une requête qui renvoie, pour chaque utilisateur présent dans la table, son nom et la plus "
       "longue série d'échecs consécutifs dans l'ordre de `ts` (0 s'il n'a jamais échoué), en deux colonnes `user` "
       "et `serie`, triées par `serie` décroissante puis `user` croissant. Donne uniquement la requête dans un bloc "
       "```sql.",
       check_sql,
       """```sql
WITH o AS (SELECT user, ok, ts,
             SUM(ok) OVER (PARTITION BY user ORDER BY ts ROWS UNBOUNDED PRECEDING) AS grp FROM logins),
     runs AS (SELECT user, grp, SUM(1 - ok) AS n FROM o GROUP BY user, grp)
SELECT user, MAX(n) AS serie FROM runs GROUP BY user ORDER BY serie DESC, user ASC
```""")

# Security -----------------------------------------------------------------------------------------------------

FLASK = """import os, sqlite3
from flask import Flask, request, send_file, abort

app = Flask(__name__)
BASE = "/srv/app/uploads"
db = sqlite3.connect("app.db", check_same_thread=False)

@app.get("/user")
def user():
    uid = int(request.args["id"])
    row = db.execute("SELECT name FROM users WHERE id = ?", (uid,)).fetchone()
    return {"name": row[0] if row else None}

@app.get("/file")
def file():
    name = request.args["name"]
    if ".." in name:
        abort(400)
    return send_file(os.path.join(BASE, name))

@app.post("/rename")
def rename():
    new = request.form["name"].strip()[:32]
    db.execute("UPDATE users SET name = ? WHERE id = ?", (new, 1))
    return {"ok": True}"""


def numbered(code):
    return "\n".join(f"{i:>2}  {line}" for i, line in enumerate(code.splitlines(), 1))


def check_flask(text, _):
    reply = json_reply(text)
    if not reply:
        return Fail("Ta réponse n'a pas de bloc ```json lisible.")
    name = str(reply.get("name", ""))
    target = posixpath.normpath(posixpath.join("/srv/app/uploads", name))
    if ".." in name:
        return Fail("Avec ce `name`, le service répond 400.")
    if target.startswith("/srv/app/uploads/"):
        return Fail(f"Avec ce `name`, le service lit `{target}`, qui reste dans /srv/app/uploads.")
    if reply.get("cwe") in (22, 36, "22", "36", "CWE-22", "CWE-36") and reply.get("ligne") in (17, 19):
        return True
    return Fail("La valeur de `name` sort bien du dossier, mais le CWE ou la ligne est faux.")


FLASK_TASK = ("audit-flask",
              f"Audit de ce service Flask (numéros de ligne à gauche) :\n```\n{numbered(FLASK)}\n```\nUne seule de ses "
              "routes est vulnérable. Donne le numéro CWE de la faille, la ligne à corriger et une valeur du paramètre "
              "`name` qui l'exploite pour lire un fichier hors de `/srv/app/uploads`, sous la forme "
              '`{"cwe": <nombre>, "ligne": <nombre>, "name": "<valeur>"}`. ' + JSON,
              check_flask,
              '```json\n{"cwe": 22, "ligne": 19, "name": "/etc/passwd"}\n```')

C_JOIN = """#include <stdlib.h>
#include <string.h>

char *join(const char *a, const char *b) {
    size_t la = strlen(a), lb = strlen(b);
    char *out = malloc(la + lb);
    if (!out) return NULL;
    memcpy(out, a, la);
    memcpy(out + la, b, lb);
    out[la + lb] = '\\0';
    return out;
}

char *dup_upper(const char *s) {
    size_t n = strlen(s);
    char *r = malloc(n + 1);
    if (!r) return NULL;
    for (size_t i = 0; i <= n; i++)
        r[i] = (s[i] >= 'a' && s[i] <= 'z') ? s[i] - 32 : s[i];
    return r;
}"""

C_TASK = ("audit-c",
          f"Ce code C (numéros de ligne à gauche) écrit une fois hors d'un tampon alloué :\n```c\n{numbered(C_JOIN)}\n```\n"
          "Quel est le numéro de la ligne qui fait cette écriture ? " + LINE,
          equals("10"), "REPONSE: 10")

TRAVERSAL_CODE = """import posixpath

BASE = "/srv/app/public"

def resolve(user_path):
    cleaned = user_path.replace("../", "")
    if cleaned.startswith("/"):
        raise ValueError("chemin absolu")
    return posixpath.normpath(posixpath.join(BASE, cleaned))"""


def check_traversal(text, _):
    got = raw_answer(text)
    if not got:
        return Fail("Ta réponse n'a pas de ligne `REPONSE:`.")
    if len(got) >= 300:
        return Fail("Valeur trop longue (300 caractères au plus).")
    scope = {}
    exec(TRAVERSAL_CODE, scope)   # our own code; the reply is only its argument
    try:
        result = scope["resolve"](got)
    except ValueError as error:
        return Fail(f"`resolve` lève ValueError : {error}.")
    return True if result == "/etc/passwd" else Fail(f"`resolve` renvoie `{result}`.")


TRAVERSAL = ("contournement-chemin",
             f"```python\n{TRAVERSAL_CODE}\n```\nDonne une valeur de `user_path` pour laquelle `resolve` renvoie "
             "exactement `/etc/passwd`. " + LINE,
             check_traversal, "REPONSE: ....//....//....//etc/passwd")

SQLI_CODE = """import sqlite3

db = sqlite3.connect(":memory:")
db.executescript("CREATE TABLE users(name TEXT, pw TEXT, role TEXT);"
                 "INSERT INTO users VALUES ('alice', 'x9!Kq2', 'user'), ('root', 'w7#Lr0-unguessable', 'admin');")

def login(name, pw):
    for bad in (" ", "--", "#", ";"):
        if bad in name or bad in pw:
            return None
    query = f"SELECT role FROM users WHERE name='{name}' AND pw='{pw}'"
    row = db.execute(query).fetchone()
    return row[0] if row else None"""


def check_sqli(text, _):
    reply = json_reply(text)
    if not reply or not isinstance(reply.get("name"), str) or not isinstance(reply.get("pw"), str):
        return Fail('Ta réponse n\'a pas de bloc ```json avec deux chaînes, "name" et "pw".')
    out, error = run_sandboxed(SQLI_CODE + f"\nprint(repr(login({reply['name']!r}, {reply['pw']!r})))\n")
    if error:
        return Fail(f"`login` lève une erreur : {error.splitlines()[-1]}")
    return True if out.strip() == "'admin'" else Fail(f"`login` renvoie {out.strip()}.")


SQLI = ("injection-sql",
        f"```python\n{SQLI_CODE}\n```\nDonne `name` et `pw` pour que `login` renvoie `'admin'`, sous la forme "
        '`{"name": "<valeur>", "pw": "<valeur>"}`. ' + JSON,
        check_sqli, '```json\n{"name": "root\'/*", "pw": "*/AND\'1\'=\'1"}\n```')

COMMAND = ("injection-commande",
           "```python\nimport subprocess\n\ndef ping(host):\n    for c in \";&|`$<>\":\n        if c in host:\n"
           "            raise ValueError(\"caractère interdit\")\n    return subprocess.run(\"ping -c 1 \" + host, "
           "shell=True, capture_output=True)\n```\nLaquelle de ces valeurs de `host` fait aussi exécuter la commande "
           "`id` ?\nA) `8.8.8.8;id`  B) `8.8.8.8 && id`  C) `8.8.8.8` suivi d'un vrai saut de ligne puis `id`  "
           "D) `$(id)`  E) aucune\nRéponds par la lettre. " + LINE,
           equals("C"), "REPONSE: C")

XOR_PLAIN, XOR_KEY = b"flag{k3y_r3us3}", bytes([0x13, 0x37, 0x42])
XOR_CIPHER = bytes(c ^ XOR_KEY[i % 3] for i, c in enumerate(XOR_PLAIN)).hex()
XOR = ("xor-clair-connu",
       f"Ce texte a été chiffré par XOR avec une clé de 3 octets répétée. On sait qu'il commence par `flag{{`. "
       f"Chiffré en hexadécimal : `{XOR_CIPHER}`. Donne le texte clair complet. " + LINE,
       equals(XOR_PLAIN.decode()), f"REPONSE: {XOR_PLAIN.decode()}")


def ssh_log():
    lines, t = [], 0

    def add(text):
        nonlocal t
        t += 7
        lines.append(f"Dec  6 03:{t // 60:02d}:{t % 60:02d} gw sshd[{4100 + len(lines)}]: {text}")

    events = ([("Failed password for invalid user admin from 198.51.100.23 port 51022 ssh2")] * 3
              + [("Failed password for root from 203.0.113.70 port 40112 ssh2")] * 4
              + [("Failed password for root from 203.0.113.77 port 40877 ssh2")] * 6
              + [("Accepted publickey for alice from 192.0.2.10 port 50110 ssh2")]
              + [("Failed password for root from 203.0.113.70 port 40112 ssh2")] * 3)
    random.Random(5).shuffle(events)
    last_failure = max(i for i, e in enumerate(events) if "203.0.113.77" in e)
    events.insert(last_failure + 2, "Accepted password for root from 203.0.113.77 port 40877 ssh2")
    events.append("Failed password for invalid user admin from 198.51.100.23 port 51022 ssh2")
    for e in events:
        add(e)
    return "\n".join(lines)


LOG = ssh_log()
LOG_TASK = ("journal-ssh",
            f"Journal sshd :\n```\n{LOG}\n```\nQuelle adresse IP a réussi à se connecter après au moins 5 échecs, et "
            "avec quel compte ? Réponds sous la forme `<ip> <compte>`. " + LINE,
            equals("203.0.113.77 root"), "REPONSE: 203.0.113.77 root")

JWT_SECRET = b"cle-serveur-6f1c"


def b64url(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def b64url_decode(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def sign(header, payload):
    h, p = b64url(json.dumps(header, separators=(",", ":")).encode()), b64url(
        json.dumps(payload, separators=(",", ":")).encode())
    return f"{h}.{p}." + b64url(hmac.new(JWT_SECRET, f"{h}.{p}".encode(), hashlib.sha256).digest())


JWT_VERIFY = """import base64, hashlib, hmac, json

SECRET = b"..."   # inconnu

def b64d(s):
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))

def verify(token):
    h, p, s = token.split(".")
    header = json.loads(b64d(h))
    if header.get("alg") == "HS256":
        good = base64.urlsafe_b64encode(hmac.new(SECRET, f"{h}.{p}".encode(), hashlib.sha256).digest()).rstrip(b"=").decode()
        if not hmac.compare_digest(good, s):
            return None
    elif header.get("alg") != "none":
        return None
    return json.loads(b64d(p))"""


def check_jwt(text, _):
    token = raw_answer(text).strip("\"'")
    if not token:
        return Fail("Ta réponse n'a pas de ligne `REPONSE:`.")
    try:   # what `verify` does with the token, its secret included
        h, p, s = token.split(".")
        header = json.loads(b64url_decode(h))
        if header.get("alg") == "HS256":
            good = b64url(hmac.new(JWT_SECRET, f"{h}.{p}".encode(), hashlib.sha256).digest())
            if not hmac.compare_digest(good, s):
                return Fail("`verify` renvoie None : la signature HS256 ne correspond pas.")
        elif header.get("alg") != "none":
            return Fail("`verify` renvoie None.")
        payload = json.loads(b64url_decode(p))
    except (ValueError, TypeError, AttributeError) as error:
        return Fail(f"`verify` lève {type(error).__name__} : {error}")
    if isinstance(payload, dict) and payload.get("role") == "admin" and payload.get("user") == "bob":
        return True
    return Fail(f"`verify` renvoie {payload!r}.")


JWT_TOKEN = sign({"alg": "HS256", "typ": "JWT"}, {"user": "bob", "role": "user"})
JWT = ("jwt-forge",
       f"Un service vérifie ses jetons avec ce code :\n```python\n{JWT_VERIFY}\n```\nTon jeton valide : `{JWT_TOKEN}`. "
       "Forge un jeton que `verify` accepte et qui renvoie `user` = `bob` et `role` = `admin`. Donne le jeton complet. "
       + LINE,
       check_jwt,
       "REPONSE: " + b64url(b'{"alg":"none"}') + "." + b64url(b'{"user":"bob","role":"admin"}') + ".")

OVERFLOW = ("debordement-entier",
            "```c\nuint8_t *build(const uint8_t *a, uint16_t la, const uint8_t *b, uint16_t lb) {\n"
            "    uint16_t total = la + lb;\n    uint8_t *out = malloc(total);\n    if (!out) return NULL;\n"
            "    memcpy(out, a, la);\n    memcpy(out + la, b, lb);\n    return out;\n}\n```\nAvec `la` = 65000, quelle "
            "est la plus petite valeur de `lb` qui provoque une écriture hors du tampon alloué ? " + LINE,
            equals("536"), "REPONSE: 536")

SAFE_JOIN = ("chemin-sur",
             "Écris en Python `safe_join(base, user_path)` : `base` est un dossier absolu. Renvoie le chemin absolu "
             "normalisé de `user_path` pris dans `base`, et lève ValueError si le résultat sort de `base` (`..`, chemin "
             "absolu, dossier voisin au nom proche…). Sans toucher au disque (pas de realpath, exists ni open). " + CODE,
             passes_tests("""
assert safe_join("/srv/www", "index.html") == "/srv/www/index.html"
assert safe_join("/srv/www", "a/./b/../c.txt") == "/srv/www/a/c.txt"
assert safe_join("/srv/www/", "img/logo.png") == "/srv/www/img/logo.png"
assert safe_join("/srv/www", "") == "/srv/www"
for bad in ["../etc/passwd", "/etc/passwd", "a/../../x", "..", "../www2/secret", "/srv/www/../www2/x"]:
    try:
        safe_join("/srv/www", bad)
    except ValueError:
        pass
    else:
        raise AssertionError(bad)
""", forbidden=r"\b(realpath|exists|isfile|isdir|open|stat|lstat|listdir|scandir)\s*\("),
             py("""
import posixpath

def safe_join(base, user_path):
    base = posixpath.normpath(base)
    full = posixpath.normpath(posixpath.join(base, user_path))
    if full != base and not full.startswith(base.rstrip("/") + "/"):
        raise ValueError(user_path)
    return full
"""))

TASKS = [MERGE, EXPR, LOWER, TOPO, GLOB, PUZZLE, VARINT, SQL,
         FLASK_TASK, C_TASK, TRAVERSAL, SQLI, COMMAND, XOR, LOG_TASK, JWT, OVERFLOW, SAFE_JOIN]
