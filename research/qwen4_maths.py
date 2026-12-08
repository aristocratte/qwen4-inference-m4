"""Math suite (design of Mythos 5.2, Dec. 7): each problem is an instance drawn by a seed from its generator, and its
reference is computed here, so that no answer can come from training data. Four families of 12 (six generators, two
instances each), plus witnesses:
- raisonnement: an argument settles it and computing hardly helps (a functional equation, an invariant, a count);
- calcul: one line of Python settles it, the control (expected at 90 % and more with the tool);
- idee-calcul: the naive program runs far past 10 s, an idea makes it a line;
- piege: small cases or floats mislead;
- difficile: an idea a level above (matrix powers at n ≈ 10^18, digit DP, Conway's pattern formula, a sieve, the
  "born on a Tuesday" trap, a tiling recurrence), added when the first sample came out at 13/13;
- temoin: the answer is an object, which the grader checks for the property asked.
The answer is the last line `REPONSE: …`: an integer or a fraction exactly, a real to 1e-6 relative, a word, or a
witness in JSON. Target on the reference setup: 40 to 60 % overall; drop what stays at 0 or 100 % over 3 seeds.

    MATHS_SEED (1): the seed of the instances. SUITE=maths in quality.py.
"""
import itertools
import json
import math
import os
import random
from fractions import Fraction

import networkx
import sympy

from qwen4_checks import LINE, Fail

SEED = int(os.environ.get("MATHS_SEED", 1))
EXACT = "Donne la valeur exacte : un entier, ou une fraction irréductible p/q."
REAL = "Donne un nombre décimal, juste à 10^-6 près en valeur relative."


def parsed_number(got):
    text = got.replace(" ", "").replace(" ", "").replace(",", ".")
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def exact(expected):
    def check(_, got):
        value = parsed_number(got)
        if value is None:
            return Fail("Ta ligne `REPONSE:` n'est pas un nombre exact (entier ou p/q).")
        return True if value == Fraction(expected) else Fail("Réponse incorrecte.")
    return check


def real(expected):
    def check(_, got):
        value = parsed_number(got)
        if value is None:
            return Fail("Ta ligne `REPONSE:` n'est pas un nombre.")
        return True if abs(float(value) - expected) <= 1e-6 * abs(expected) else Fail("Réponse incorrecte.")
    return check


def word(expected):
    def check(_, got):
        return True if got.strip().lower() == expected else Fail("Réponse incorrecte.")
    return check


def witness(holds):
    """A check of a JSON witness: holds(value) is None when it has the property, else what it lacks."""
    def check(_, got):
        try:
            value = json.loads(got)
        except ValueError:
            return Fail("Ta ligne `REPONSE:` n'est pas du JSON valide.")
        try:
            why = holds(value)
        except (TypeError, ValueError, KeyError, IndexError, networkx.NetworkXError) as error:
            why = f"témoin illisible ({error})"
        return True if why is None else Fail(f"Ton témoin ne convient pas : {why}.")
    return check


# --- raisonnement: reasoning ---

def equation(rng):
    a, b, n = rng.choice([2, 4, 6, 8]), rng.randint(2, 9), rng.randint(7, 40)
    return (f"Une fonction f de ℚ dans ℚ vérifie f(x + y) = f(x) + f(y) + {a}xy pour tous x et y rationnels, et "
            f"f(1) = {b}. Que vaut f({n}) ?", exact(a * n * n // 2 + (b - a // 2) * n), a * n * n // 2 + (b - a // 2) * n)


def parite(rng):
    n = rng.randint(1000, 3000)
    answer = "pair" if n * (n + 1) // 2 % 2 == 0 else "impair"
    return (f"On écrit au tableau les entiers de 1 à {n}. À chaque coup, on efface deux nombres a et b et on écrit "
            f"|a − b|. Quand il ne reste qu'un nombre, est-il pair ou impair ? Réponds pair ou impair.",
            word(answer), answer)


def tiroirs(rng):
    colors = ["rouges", "vertes", "bleues", "jaunes"][:rng.randint(3, 4)]
    k = rng.randint(3, 7)
    counts = [rng.randint(1, 12) for _ in colors]
    counts[rng.randrange(len(counts))] = rng.randint(k, k + 8)   # some color can give k balls
    answer = sum(min(c, k - 1) for c in counts) + 1
    listed = ", ".join(f"{c} {name}" for c, name in zip(counts, colors))
    return (f"Un sac contient {listed}. Combien faut-il en tirer au minimum, sans regarder, pour être sûr d'avoir "
            f"{k} boules de la même couleur ?", exact(answer), answer)


def menteurs(rng):
    names = ["A", "B", "C"]
    said = [(f"{x} ment toujours", lambda v, x=x: not v[x]) for x in names]
    said += [(f"{x} dit toujours la vérité", lambda v, x=x: v[x]) for x in names]
    for x, y in itertools.combinations(names, 2):
        said += [(f"{x} et {y} sont du même type", lambda v, x=x, y=y: v[x] == v[y]),
                 (f"{x} et {y} ne sont pas du même type", lambda v, x=x, y=y: v[x] != v[y])]
    for k in range(4):
        plural = "s" if k > 1 else ""
        said.append((f"il y a exactement {k} menteur{plural} parmi nous trois",
                     lambda v, k=k: sum(not t for t in v.values()) == k))
        if k:
            said.append((f"il y a au moins {k} menteur{plural} parmi nous trois",
                         lambda v, k=k: sum(not t for t in v.values()) >= k))
    while True:
        speakers = sorted(rng.sample(names, 2))
        claims = {s: rng.choice([c for c in said if not c[0].startswith(s + " ")]) for s in speakers}
        solutions = [v for v in (dict(zip(names, t)) for t in itertools.product([True, False], repeat=3))
                     if all(v[s] == claims[s][1](v) for s in speakers)]
        liars = {sum(not t for t in v.values()) for v in solutions}
        if len(solutions) > 1 and len(liars) == 1:   # the types are open, their count is not
            break
    lines = " ".join(f"{s} dit : « {claims[s][0][0].upper() + claims[s][0][1:]}. »" for s in speakers)
    answer = liars.pop()
    return (f"Sur une île, chaque habitant dit toujours la vérité ou ment toujours. On rencontre A, B et C. {lines} "
            f"Combien de menteurs y a-t-il parmi A, B et C ?", exact(answer), answer)


def diagonales(rng):
    n = rng.randint(9, 40)
    return (f"Les diagonales d'un polygone convexe à {n} côtés se coupent en des points intérieurs. Combien de ces "
            f"points y a-t-il au plus ?", exact(math.comb(n, 4)), math.comb(n, 4))


def rectangle(rng):
    a, b = rng.randint(10**8, 10**9), rng.randint(10**8, 10**9)
    g = rng.choice([1, 6, 12, 35])
    a, b = a * g, b * g
    answer = a + b - math.gcd(a, b)
    return (f"Un rectangle de {a} × {b} cases unités est quadrillé. Combien de cases sa diagonale traverse-t-elle "
            f"(en passant par leur intérieur) ?", exact(answer), answer)


# --- calcul: computing ---

def chiffres(rng):
    a, e = rng.randint(2, 9), rng.randint(1000, 5000)
    answer = sum(map(int, str(a ** e)))
    return f"Quelle est la somme des chiffres de {a}^{e} ?", exact(answer), answer


def premiers(rng):
    n = rng.randint(10**6, 5 * 10**6)
    answer = int(sympy.primepi(n))
    return f"Combien y a-t-il de nombres premiers inférieurs ou égaux à {n} ?", exact(answer), answer


def puissance(rng):
    a, e, m = rng.randint(10**5, 10**9), rng.randint(10**5, 10**12), rng.choice([10**9 + 7, 998244353, 10**9 + 9])
    return f"Quel est le reste de la division de {a}^{e} par {m} ?", exact(pow(a, e, m)), pow(a, e, m)


def diviseurs(rng):
    n = rng.randint(9, 16)
    answer = int(sympy.divisor_sigma(math.factorial(n)))
    return f"Quelle est la somme des diviseurs positifs de {n}! ?", exact(answer), answer


def binomial(rng):
    n, p = rng.randint(10**4, 10**5), rng.choice([10**9 + 7, 998244353])
    k = rng.randint(n // 4, n // 2)
    answer = math.comb(n, k) % p
    return f"Quel est le reste de la division de C({n}, {k}) par {p} ?", exact(answer), answer


def fibonacci(rng):
    n, m = rng.randint(10**4, 10**5), rng.randint(10**6, 10**7)
    a, b = 0, 1
    for _ in range(n):
        a, b = b, (a + b) % m
    return (f"Avec F(0) = 0, F(1) = 1 et F(n + 1) = F(n) + F(n − 1), quel est le reste de F({n}) modulo {m} ?",
            exact(a), a)


# --- idee-calcul: an idea, then computing ---

def divisibilite(rng):
    a, b, n = rng.randint(15, 25), rng.randint(3, 8), rng.randint(10**14, 10**16)
    p, q, modulus = 2 ** a, 3 ** b, 2 ** a * 3 ** b
    residues = {sympy.ntheory.modular.crt([p, q], [x, y])[0] for x in (0, p - 1) for y in (0, q - 1)}
    answer = sum((n - r) // modulus + 1 for r in residues if r >= 1) + sum(n // modulus for r in residues if r == 0)
    return (f"Combien d'entiers n de 1 à {n} sont tels que n(n + 1) soit divisible par 2^{a} × 3^{b} ?",
            exact(answer), answer)


def zeros(rng):
    n = rng.randint(10**11, 10**13)
    answer, power = 0, 5
    while power <= n:
        answer, power = answer + n // power, power * 5
    return f"Par combien de zéros se termine l'écriture décimale de {n}! ?", exact(answer), answer


def telescopage(rng):
    a, n = rng.randint(1, 4), rng.randint(10**11, 10**13)
    answer = sum(Fraction(1, j) - Fraction(1, n + j) for j in range(1, a + 1)) / a
    return (f"Que vaut la somme, pour k allant de 1 à {n}, de 1 / (k(k + {a})) ? {EXACT}", exact(answer),
            f"{answer.numerator}/{answer.denominator}")


def jeu(rng):
    moves = sorted(rng.sample(range(1, 9), 3))
    if 1 not in moves:
        moves[0] = 1
    n = rng.randint(10**15, 10**16)
    wins = [False] * 4000   # wins[i]: the player to move with i tokens left wins
    for i in range(1, 4000):
        wins[i] = any(m <= i and not wins[i - m] for m in moves)
    period = next(p for p in range(1, 1000) if all(wins[i] == wins[i + p] for i in range(1000, 3000)))
    position = 1000 + (n - 1000) % period
    answer = "oui" if wins[position] else "non"
    listed = ", ".join(map(str, moves[:-1])) + f" ou {moves[-1]}"
    return (f"Deux joueurs retirent à tour de rôle {listed} jetons d'un tas ; celui qui prend le dernier jeton gagne. "
            f"Le tas compte {n} jetons. Le premier joueur a-t-il une stratégie gagnante ? Réponds oui ou non.",
            word(answer), answer)


def somme_diviseurs(rng):
    n = rng.randint(10**11, 10**12)
    root = math.isqrt(n)
    answer = 2 * sum(n // i for i in range(1, root + 1)) - root * root
    return (f"Notons d(k) le nombre de diviseurs positifs de k. Que vaut d(1) + d(2) + … + d({n}) ?",
            exact(answer), answer)


def reseau(rng):
    r = rng.randint(10**5, 2 * 10**5)
    answer = sum(2 * math.isqrt(r * r - x * x) + 1 for x in range(-r, r + 1))
    return (f"Combien de points (x, y) à coordonnées entières vérifient x² + y² ≤ {r}² ?", exact(answer), answer)


# --- piege: traps ---

def cercle(rng):
    n = rng.randint(7, 16)
    answer = math.comb(n, 4) + math.comb(n, 2) + 1
    return (f"On place {n} points sur un cercle, en position générale (trois cordes ne passent jamais par un même point "
            f"intérieur), et on trace toutes les cordes qui les relient. En combien de régions le disque est-il "
            f"découpé ?", exact(answer), answer)


def racine(rng):
    b = rng.choice([10**7, 3 * 10**7, 10**8, 7 * 10**8, 10**9]) + rng.randint(1, 999)
    answer = 2 / (b + math.sqrt(b * b - 4))   # the small root, without the cancellation of (b - √(b² - 4)) / 2
    return (f"Donne la plus petite racine de x² − {b}x + 1 = 0. {REAL}", real(answer), f"{answer:.12e}")


def euler_premiers(rng):
    n = rng.randint(60, 250)
    answer = sum(sympy.isprime(k * k + k + 41) for k in range(n + 1))
    return (f"Pour combien d'entiers k de 0 à {n} le nombre k² + k + 41 est-il premier ?", exact(answer), answer)


def pseudopremier(rng):
    a = rng.choice([2, 3, 5, 7, 11, 13])
    n = next(n for n in range(a + 2, 10**6) if not sympy.isprime(n) and math.gcd(a, n) == 1 and pow(a, n - 1, n) == 1)
    return (f"Quel est le plus petit entier n > {a + 1}, non premier et premier avec {a}, tel que {a}^(n − 1) − 1 "
            f"soit divisible par n ?", exact(n), n)


def portes(rng):
    n = rng.randint(4, 12)
    m = rng.randint(1, n - 2)
    answer = Fraction(n - 1, n * (n - m - 1))
    return (f"Un jeu propose {n} portes : un prix derrière l'une, rien derrière les autres. Tu en choisis une. "
            f"L'animateur, qui sait où est le prix, ouvre {m} autre{'s' if m > 1 else ''} porte{'s' if m > 1 else ''} "
            f"vide{'s' if m > 1 else ''}, choisie{'s' if m > 1 else ''} au hasard parmi celles qu'il peut ouvrir. "
            f"Tu changes alors pour une des portes encore fermées, au hasard. Quelle est ta probabilité de gagner ? "
            f"{EXACT}", exact(answer), f"{answer.numerator}/{answer.denominator}")


def anniversaires(rng):
    k = rng.randint(15, 60)
    p = 1.0
    for i in range(k):
        p *= (365 - i) / 365
    answer = 1 - p
    return (f"Dans un groupe de {k} personnes aux anniversaires indépendants et uniformes sur 365 jours, quelle est "
            f"la probabilité qu'au moins deux aient le même anniversaire ? {REAL}", real(answer), f"{answer:.12f}")


# --- difficile: hard (added after the first sample, 13/13 on Dec. 7: the suite did not tell setups apart) ---

def recurrence(rng):
    p, q, a0, a1 = rng.randint(2, 9), rng.randint(2, 9), rng.randint(1, 9), rng.randint(1, 9)
    n, m = rng.randint(10**17, 10**18), rng.choice([10**9 + 7, 998244353])

    def mul(x, y):
        return [[(x[i][0] * y[0][j] + x[i][1] * y[1][j]) % m for j in range(2)] for i in range(2)]
    result, power, e = [[1, 0], [0, 1]], [[p, q], [1, 0]], n
    while e:
        if e & 1:
            result = mul(result, power)
        power, e = mul(power, power), e >> 1
    answer = (result[1][0] * a1 + result[1][1] * a0) % m
    return (f"La suite a vérifie a(0) = {a0}, a(1) = {a1} et a(n + 1) = {p}·a(n) + {q}·a(n − 1). Quel est le reste de "
            f"a({n}) modulo {m} ?", exact(answer), answer)


def chiffres_divisibles(rng):
    k, d = rng.randint(15, 18), rng.choice([7, 11, 13, 17])
    ways = [1] + [0] * (d - 1)
    for _ in range(k):
        ways = [sum(ways[(r - digit) % d] for digit in range(10)) for r in range(d)]
    answer = ways[0] - 1 + (1 if 1 % d == 0 else 0)
    return (f"Combien d'entiers de 1 à 10^{k} ont une somme des chiffres divisible par {d} ?", exact(answer), answer)


def motif(rng):
    """Conway: the expected number of fair flips before a pattern is the sum of 2^k over its prefixes that are also
    suffixes; a pattern with such an overlap is the trap."""
    while True:
        pattern = "".join(rng.choice("PF") for _ in range(rng.randint(4, 6)))
        if any(pattern[:k] == pattern[-k:] for k in range(1, len(pattern))):
            break
    answer = sum(2 ** k for k in range(1, len(pattern) + 1) if pattern[:k] == pattern[-k:])
    return (f"On lance une pièce équilibrée jusqu'à voir apparaître, d'affilée, la suite {pattern} (P pour pile, F pour "
            f"face). Combien de lancers faut-il en moyenne ?", exact(answer), answer)


def somme_phi(rng):
    n = rng.randint(3 * 10**5, 6 * 10**5)
    phi = list(range(n + 1))
    for prime in range(2, n + 1):
        if phi[prime] == prime:
            for multiple in range(prime, n + 1, prime):
                phi[multiple] -= phi[multiple] // prime
    answer = sum(phi[1:])
    return f"Que vaut φ(1) + φ(2) + … + φ({n}), où φ est l'indicatrice d'Euler ?", exact(answer), answer


def mardi(rng):
    k, trait = rng.choice([(7, "est né un mardi"), (12, "est né en mars")])
    answer = Fraction(2 * k - 1, 4 * k - 1)
    return (f"Une famille a deux enfants. On sait qu'au moins l'un d'eux est un garçon qui {trait}. Les sexes et les "
            f"dates de naissance sont indépendants et uniformes. Quelle est la probabilité que les deux enfants soient "
            f"des garçons ? {EXACT}", exact(answer), f"{answer.numerator}/{answer.denominator}")


def pavage(rng):
    n = rng.choice(range(40, 82, 2))
    f = {0: 1, 2: 3}
    for m in range(4, n + 1, 2):
        f[m] = 4 * f[m - 2] - f[m - 4]
    return (f"De combien de façons peut-on paver un rectangle de 3 × {n} cases avec des dominos de 1 × 2 ?",
            exact(f[n]), f[n])


# --- temoin: witnesses ---

def petersen(_):
    def holds(edges):
        graph = networkx.Graph([tuple(e) for e in edges])
        if graph.number_of_nodes() != 10 or any(d != 3 for _, d in graph.degree()):
            return "il faut 10 sommets, chacun de degré 3"
        girth = networkx.girth(graph)
        return None if girth >= 5 else f"il a un cycle de longueur {girth}"
    return ("Donne un graphe à 10 sommets, numérotés de 0 à 9, où chaque sommet a exactement 3 voisins et sans cycle "
            "de longueur 3 ni 4. Sur la ligne de réponse, la liste JSON de ses arêtes, par exemple [[0, 1], [0, 2], …].",
            witness(holds), json.dumps([[i, (i + 1) % 5] for i in range(5)] + [[i, i + 5] for i in range(5)]
                                       + [[5 + i, 5 + (i + 2) % 5] for i in range(5)]))


def magic_square(n):
    """A magic square for n = 4 (the doubly even pattern) or n odd (the Siamese method)."""
    if n % 4 == 0:
        return [[n * n - (n * i + j) if (i % 4 == j % 4) or ((i + j) % 4 == 3) else n * i + j + 1 for j in range(n)]
                for i in range(n)]
    square, i, j = [[0] * n for _ in range(n)], 0, n // 2
    for value in range(1, n * n + 1):
        square[i][j] = value
        if square[(i - 1) % n][(j + 1) % n]:
            i = (i + 1) % n
        else:
            i, j = (i - 1) % n, (j + 1) % n
    return square


def magique(rng):
    n = rng.choice([4, 5, 7])

    def holds(square):
        values = sorted(v for row in square for v in row)
        if len(square) != n or any(len(row) != n for row in square) or values != list(range(1, n * n + 1)):
            return f"il faut un carré {n} × {n} qui utilise chaque entier de 1 à {n * n} une fois"
        target = n * (n * n + 1) // 2
        lines = [list(row) for row in square] + [list(col) for col in zip(*square)]
        lines += [[square[i][i] for i in range(n)], [square[i][n - 1 - i] for i in range(n)]]
        return None if all(sum(line) == target for line in lines) else "une ligne, une colonne ou une diagonale a une autre somme"
    return (f"Donne un carré magique {n} × {n} : les entiers de 1 à {n * n}, chacun une fois, avec la même somme sur "
            f"chaque ligne, chaque colonne et les deux diagonales. Sur la ligne de réponse, la liste JSON de ses "
            f"lignes.", witness(holds), json.dumps(magic_square(n)))


def automorphe(rng):
    """x² ≡ x (mod 10^k) when x is 0 or 1 modulo 2^k and modulo 5^k: two solutions besides 0 and 1, by CRT."""
    while True:
        k = rng.randint(5, 14)
        solutions = [int(sympy.ntheory.modular.crt([2 ** k, 5 ** k], [x, y])[0]) for x, y in ((0, 1), (1, 0))]
        fitting = [x for x in solutions if len(str(x)) == k]
        if fitting:
            break

    def holds(value):
        if not isinstance(value, int) or len(str(value)) != k:
            return f"il faut un entier de {k} chiffres"
        return None if value * value % 10 ** k == value else "son carré ne se termine pas par lui"
    reference = fitting[0]
    return (f"Donne un entier de exactement {k} chiffres dont le carré se termine par ce même entier. Sur la ligne "
            f"de réponse, l'entier seul.", witness(holds), reference)


FAMILIES = {"raisonnement": [equation, parite, tiroirs, menteurs, diagonales, rectangle],
            "calcul": [chiffres, premiers, puissance, diviseurs, binomial, fibonacci],
            "idee-calcul": [divisibilite, zeros, telescopage, jeu, somme_diviseurs, reseau],
            "piege": [cercle, racine, euler_premiers, pseudopremier, portes, anniversaires],
            "difficile": [recurrence, chiffres_divisibles, motif, somme_phi, mardi, pavage]}
WITNESSES = [petersen, magique, automorphe]


def built():
    """(name, prompt, check, reference reply) of every problem, instances drawn from SEED."""
    tasks = []
    for family, generators in FAMILIES.items():
        for generator in generators:
            for instance in (1, 2):
                rng = random.Random(f"{SEED}-{generator.__name__}-{instance}")
                question, check, answer = generator(rng)
                tasks.append((f"{family}-{generator.__name__.replace('_', '-')}-{instance}", f"{question} {LINE}",
                              check, f"REPONSE: {answer}"))
    for generator in WITNESSES:
        question, check, answer = generator(random.Random(f"{SEED}-{generator.__name__}"))
        tasks.append((f"temoin-{generator.__name__}", f"{question} {LINE}", check, f"REPONSE: {answer}"))
    return tasks


TASKS = built()
