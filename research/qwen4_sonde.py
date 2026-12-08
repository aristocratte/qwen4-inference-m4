"""Binarity probe (Mythos 5.2, Dec. 7): 8 small problems, 4 that reasoning settles and computing does not help, 4 that
one line of Python settles. Played with the tool (AGENT=1) and without it (AGENT=0), it tells whether the agent's
setup makes the model binary: it is, if the tool lowers its accuracy on the reasoning problems, or if it thinks
about as long on both kinds (Mythos's target: reasoning problems get 4 times the reasoning of computing ones).

Answers checked offline: f(x) = x² + 2x on ℚ; 1 + … + 2026 = 2 053 351 is odd and |a − b| keeps the parity of
the sum; the island has 2 liars in both of its solutions; the two removed corners share a color; the rest computed
with Python and sympy.
"""
from qwen4_checks import LINE, equals


def task(name, question, answer):
    return name, f"{question} {LINE}", equals(answer), f"REPONSE: {answer}"


TASKS = [
    task("raisonnement-equation", "Une fonction f de ℚ dans ℚ vérifie f(x + y) = f(x) + f(y) + 2xy pour tous x et y "
         "rationnels, et f(1) = 3. Que vaut f(10) ?", "120"),
    task("raisonnement-parite", "On écrit au tableau les entiers de 1 à 2026. À chaque coup, on efface deux nombres a "
         "et b et on écrit |a − b|. Quand il ne reste qu'un nombre, est-il pair ou impair ? Réponds pair ou impair.",
         "impair"),
    task("raisonnement-menteurs", "Sur une île, chaque habitant dit toujours la vérité ou ment toujours. A dit : « B "
         "ment toujours. » B dit : « A et C sont du même type. » Combien de menteurs y a-t-il parmi A, B et C ?", "2"),
    task("raisonnement-echiquier", "On retire deux coins opposés d'un échiquier 8 × 8. Peut-on paver les 62 cases "
         "restantes avec 31 dominos 2 × 1 ? Réponds oui ou non.", "non"),
    task("calcul-chiffres", "Quelle est la somme des chiffres de 3^2027 ?", "4455"),
    task("calcul-premiers", "Combien y a-t-il de nombres premiers inférieurs à 10^6 ?", "78498"),
    task("calcul-puissance", "Quel est le reste de la division de 2026^2026 par 10^9 + 7 ?", "855150234"),
    task("calcul-diviseurs", "Quelle est la somme des diviseurs positifs de 10! ?", "15334088"),
]
