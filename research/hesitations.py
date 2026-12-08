"""How much a run hesitated: per try of each task, the reasoning's length, its hesitation markers, the share of its
paragraphs that repeat an earlier one word for word (the loops greedy decoding falls into), the python calls and the
reasoning steps the agent's limit closed.

    python3 -I hesitations.py RUN.live.txt [OTHER.live.txt …]

Reads the live logs quality.py writes, in English since Dec. 8 and in French before. One line a try, then the run's
totals: the figure to compare between the model and an edited variant (weights.py) is the markers per 1000 words of
reasoning.
"""
import re
import sys

MARKERS = re.compile(r"\b(wait|actually|hmm+|let me reconsider|hold on|on second thought)\b", re.I)
ANSI = re.compile(r"\x1b\[[0-9;]*m")
TRY = re.compile(r"^▶ (\S+) · (?:try|essai) (\d+)$", re.M)
CUT = re.compile(r"\[(?:reasoning closed at the step's limit|réflexion fermée à la limite de l'étape)\]")
THINK = re.compile(r"<think>\n(.*?)(?:\n</think>|\Z)", re.S)


def tries(text):
    """(task, try, reasoning, tool calls, verdict) of each try in a live log: python in the bench's loop, pi's tools
    in its harness."""
    starts = list(TRY.finditer(text))
    for match, following in zip(starts, starts[1:] + [None]):
        body = text[match.end():following.start() if following else len(text)]
        verdict = ("passed" if re.search(r"\n✓ (?:passed|réussi)", body) else
                   "refused" if re.search(r"\n✗ (?:refused|refusé)", body) else "running")
        yield (match.group(1), int(match.group(2)), "\n".join(THINK.findall(body)), len(re.findall(r"\n\$ (?:python|bash|read|edit|write)\n", body)),
               len(CUT.findall(body)), verdict)


def repeated(reasoning):
    """Of the reasoning's paragraphs of more than 40 characters: (how many, how many repeat an earlier one exactly)."""
    paragraphs = [p.strip() for block in reasoning.split("\n") for p in [block] if len(p.strip()) > 40]
    seen, again = set(), 0
    for paragraph in paragraphs:
        again += paragraph in seen
        seen.add(paragraph)
    return len(paragraphs), again


def main(paths):
    for path in paths:
        text = ANSI.sub("", open(path, encoding="utf-8", errors="replace").read())
        print(f"\n{path}\ntask                        try  reasoning words    markers  per 1000 words  repeated  "
              "   tool calls   reasonings closed  verdict")
        words = markers = calls = cuts = lines = again = 0
        for task, attempt, reasoning, python_calls, cut, verdict in tries(text):
            n, found = len(reasoning.split()), len(MARKERS.findall(reasoning))
            seen, repeats = repeated(reasoning)
            words, markers, calls, cuts = words + n, markers + found, calls + python_calls, cuts + cut
            lines, again = lines + seen, again + repeats
            print(f"{task:25} {attempt:>5}  {n:>17}  {found:>9}  {1000 * found / max(n, 1):>14.1f}  "
                  f"{100 * repeats / max(seen, 1):>7.0f} %  {python_calls:>13}  {cut:>18}  {verdict}")
        print(f"{'total':25} {'':>5}  {words:>17}  {markers:>9}  {1000 * markers / max(words, 1):>14.1f}  "
              f"{100 * again / max(lines, 1):>7.0f} %  {calls:>13}  {cuts:>18}")


if __name__ == "__main__":
    main(sys.argv[1:])
