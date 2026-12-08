"""Weight-space analysis and editing of the served Qwen4 GGUF (qwen4 model), without loading the model.

Qwen4's blocks write 2048-value outputs that are added to its four residual streams, so a behaviour carried by one
direction of that space can be weakened by taking the direction out of what the blocks write: W' = W - a d (d^T W),
the edit SC117's abliteration made for refusals. This looks for the direction of the hesitation loops ("Wait",
"Actually", "Hmm", "Let me reconsider") and prepares that edit.

  python3 -I weights.py refusal UNSLOTH_GGUF          recovers the abliteration's direction against Unsloth's original
                                                       first file of the same quant: checks that the served file
                                                       carries the rank-1 edit above
  python3 -I weights.py hesitation                    the direction the output head reads the hesitation tokens on
  python3 -I weights.py writers DIRECTION             how much each layer's writers write along a direction
  python3 -I weights.py dry-run DIRECTION [options]   the edit computed and measured, nothing written
  python3 -I weights.py build NAME DIRECTION [options]
                                                       a variant: an APFS clone of the model, patched in place, so it
                                                       takes only the edited tensors' bytes on the disk
  python3 -I weights.py verify NAME                   the variant against the model: only the edited tensors differ,
                                                       and Splash accepts the file (no weight loaded on the GPU)

DIRECTION is a name saved by `refusal` or `hesitation`, or a .npy file of 2048 values (one read from activations).
Options of dry-run and build: --layers 26-39 (the default; 0-39), --families mixer,shared (mixer: ssm_out and
attn_output; shared: ffn_down_shexp), --force 1.0, --all. The direction is taken out of the input columns that
write along it far more than chance, as Weight-Space Programming edited 64 columns of two layers; --all takes it out
of every column, as an abliteration does. The values of an edited column are rounded on the grid its blocks already
have, and every other weight keeps its bits.
The routed experts (ffn_down_exps, 2 to 3 bits a weight, codebook formats) are measured, not edited yet.
Needs numpy and gguf (pip install gguf). Directions and reports: $QWEN4_MODELS/weights; variants:
$QWEN4_MODELS/variants.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import gguf
import numpy as np
from gguf import quants

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "install"))
import models  # noqa: E402  the installer knows which quant is served

WORK = models.DATA / "weights"
VARIANTS = models.DATA / "variants"
DRAFT = Path(os.environ.get("SPLASH_DRAFT", models.DRAFT))
HIDDEN = 2048
LAYERS = range(40)   # blk.40 is the next-token head, which no residual stream reads
FAMILIES = {"mixer": ("ssm_out", "attn_output"), "shared": ("ffn_down_shexp",), "experts": ("ffn_down_exps",)}
EDITABLE = ("mixer", "shared")
HESITATION = ("Wait", "wait", "Actually", "actually", "Hmm", "hmm", "reconsider")
PROCEED = ("So", "Thus", "Therefore", "Now", "Then", "Next", "First", "Let")   # what a decided step starts with
CONTROLS = ("</think>", "Ċ", ".", ",", "Ġthe", "Ġ(", "def", "import", "print")     # tokens the edit must leave alone
RANDOM_DIRECTIONS = 16
STRONG = 5 / np.sqrt(HIDDEN)   # a column's cosine with a direction five deviations from chance
Q6_K, Q8_0 = gguf.GGMLQuantizationType.Q6_K, gguf.GGMLQuantizationType.Q8_0


def model_path():
    quant = models.active()
    if quant is None:
        sys.exit("No model to read: choose one with qwen4 model <quant>.")
    return quant.first


class Model:
    """A GGUF's tensors as float arrays, rows the 2048 outputs: (2048, inputs) or (experts, 2048, inputs)."""

    def __init__(self, path, mode="r"):
        self.path, self.reader = Path(path), gguf.GGUFReader(path, mode)
        self.tensors = {t.name: t for t in self.reader.tensors}

    def weights(self, name):
        tensor = self.tensors[name]
        return quants.dequantize(tensor.data, tensor.tensor_type)

    def writers(self, layer, families):
        """(family, tensor name) of the layer's tensors that write into the streams."""
        names = [(family, f"blk.{layer}.{kind}.weight") for family in families for kind in FAMILIES[family]]
        return [(family, name) for family, name in names if name in self.tensors]

    def vocabulary(self):
        field = self.reader.fields["tokenizer.ggml.tokens"]
        return [bytes(field.parts[i]).decode("utf-8", "replace") for i in field.data]

    def unembedding(self, rows=None, chunk=8192):
        """The output head's rows (token by 2048), all of them in chunks or the ones named."""
        tensor = self.tensors["output.weight"]
        if rows is not None:
            return quants.dequantize(tensor.data[np.asarray(rows)], tensor.tensor_type)
        return (quants.dequantize(tensor.data[i:i + chunk], tensor.tensor_type)
                for i in range(0, tensor.data.shape[0], chunk))


def unit(vector):
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def load_direction(name):
    path = Path(name) if name.endswith(".npy") else WORK / f"{name}.npy"
    if not path.exists():
        sys.exit(f"Direction not found: {path}")
    direction = np.load(path)
    if direction.shape != (HIDDEN,):
        sys.exit(f"{path}: expected {HIDDEN} values, found {direction.shape}")
    return unit(direction), path


def save_direction(name, direction, details):
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(WORK / f"{name}.npy", direction)
    (WORK / f"{name}.json").write_text(json.dumps(details, ensure_ascii=False, indent=1))
    print(f"\n  direction saved: {WORK / f'{name}.npy'}")


# The abliteration, as a check of the method ---------------------------------------------------------------------

def refusal(unsloth):
    """SC117's edit read back from the shared experts' down projections (Q8_0 in both files): the change of each
    layer is fitted as two directions taken out of what the tensor writes, W' = W - U A (U^T W)."""
    if not Path(unsloth).is_file():
        sys.exit(f"Unsloth's file not found: {unsloth}")
    edited, original = Model(model_path()), Model(unsloth)
    planes, rows = [], []
    for layer in range(8, 34):
        name = f"blk.{layer}.ffn_down_shexp.weight"
        before = original.weights(name)
        delta = edited.weights(name) - before
        left, singular, _ = np.linalg.svd(delta, full_matrices=False)
        plane = left[:, :2]
        read = plane.T @ before
        strength = -(plane.T @ delta) @ read.T @ np.linalg.inv(read @ read.T)
        rest = np.linalg.norm(delta + plane @ strength @ read) / np.linalg.norm(delta)
        planes.append(plane)
        rows.append((layer, np.linalg.norm(delta) / np.linalg.norm(before), (singular[:2] ** 2).sum() / (singular ** 2).sum(),
                     rest, np.linalg.eigvals(strength).real))
    shared = np.linalg.svd(np.hstack(planes), full_matrices=False)[0][:, :2]
    print("layer   changed by  share of 2 directions  rest of the fit  forces      in the shared plane")
    for (layer, change, share, rest, forces), plane in zip(rows, planes):
        print(f"{layer:>5}   {change:9.2%}   {share:20.3f}   {rest:15.3f}   {forces[0]:4.2f} {forces[1]:4.2f}   "
              f"{np.linalg.norm(shared.T @ plane) ** 2 / 2:19.3f}")
    save_direction("refusal", unit(shared[:, 0]), {"source": "first shared direction of (SC117 - Unsloth) in "
                                                             "ffn_down_shexp, layers 8 to 33"})


# The hesitation direction, read on the output head ---------------------------------------------------------------

def hesitation():
    """What the hesitation tokens share in the rows of the output head, once what they share with the tokens that
    move a reasoning on and with frequent tokens is taken out: taking a direction out of the writers stops them
    pushing either way along it, so the direction must be one whose other end means nothing."""
    model = Model(model_path())
    vocabulary = model.vocabulary()
    index = {token: i for i, token in enumerate(vocabulary)}
    mean = np.zeros(HIDDEN, np.float64)
    for part in model.unembedding():
        mean += part.sum(axis=0)
    mean = (mean / len(vocabulary)).astype(np.float32)

    def rows_of(ids):
        """The tokens' rows, centred on the vocabulary's mean and of length 1 (cosines with them are plain dots)."""
        order = np.argsort(ids)   # the file's rows are read in increasing order
        rows = model.unembedding(np.asarray(ids)[order])[np.argsort(order)] - mean
        return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-6)

    def tokens_of(words):
        return [token for word in words for token in (word, "Ġ" + word) if token in index]

    def mean_pair_cosine(units):
        return ((units @ units.T).sum() - len(units)) / (len(units) * (len(units) - 1))

    hesitating, proceeding = tokens_of(HESITATION), tokens_of(PROCEED)
    hesitant, decided = rows_of([index[t] for t in hesitating]), rows_of([index[t] for t in proceeding])
    controls = rows_of([index[t] for t in CONTROLS])
    kept_out = np.linalg.qr(np.stack([decided.mean(axis=0), controls.mean(axis=0)]).T)[0]
    direction = hesitant.mean(axis=0)
    direction = unit(direction - kept_out @ (kept_out.T @ direction))
    random = np.random.default_rng(0)
    chance = [mean_pair_cosine(rows_of(random.choice(len(vocabulary), len(hesitating), replace=False))) for _ in range(200)]
    together = mean_pair_cosine(hesitant)
    print(f"  {len(hesitating)} hesitation tokens: mean cosine between them {together:.3f} "
          f"(random tokens: {np.mean(chance):.3f} ± {np.std(chance):.3f})")
    for label, tokens, rows in (("hesitation", hesitating, hesitant), ("proceeding", proceeding, decided),
                                ("controls", CONTROLS, controls)):
        print(f"  {label} : " + "  ".join(f"{t.replace('Ġ', '␣').replace('Ċ', '⏎')} {row @ direction:+.2f}" for t, row in zip(tokens, rows)))

    scores = np.concatenate([(part - mean) @ direction / np.maximum(np.linalg.norm(part - mean, axis=1), 1e-6)
                             for part in model.unembedding()])
    order = np.argsort(-scores)
    for label, ids in (("favours most", order[:30]), ("holds back most", order[::-1][:30])):
        print(f"  the direction {label}: " + "  ".join(f"{vocabulary[i].replace('Ġ', '␣')}({scores[i]:+.2f})" for i in ids))
    save_direction("hesitation", direction, {
        "source": "output.weight: mean of the hesitation tokens, orthogonal to the means of the proceeding tokens and of the controls",
        "hesitation": hesitating, "proceeding": proceeding, "cosine_between_hesitation_tokens": float(together),
        "chance": [float(np.mean(chance)), float(np.std(chance))],
        "favours": [vocabulary[i] for i in order[:30]], "holds_back": [vocabulary[i] for i in order[::-1][:30]]})


# What writes along a direction -----------------------------------------------------------------------------------

def probes(direction):
    """The direction, then random unit directions that say what chance gives."""
    random = np.random.default_rng(1).standard_normal((RANDOM_DIRECTIONS, HIDDEN)).astype(np.float32)
    return np.vstack([direction, random / np.linalg.norm(random, axis=1, keepdims=True)])


def alignment(weights, basis):
    """Of (2048, inputs) weights: each probe's gain (how much the tensor writes along it, 1 for a direction like
    any other), and each input column's cosine with the first probe."""
    read = basis @ weights                                        # (probes, inputs)
    gains = np.linalg.norm(read, axis=1) / (np.linalg.norm(weights) / np.sqrt(HIDDEN))
    cosines = read[0] / np.maximum(np.linalg.norm(weights, axis=0), 1e-12)
    return gains, cosines


def writers(name):
    direction, path = load_direction(name)
    model, basis, report = Model(model_path()), probes(direction), {}
    print("layer   family      gain   chance     deviations  strong columns       |cos| max")
    for layer in LAYERS:
        for family, tensor in model.writers(layer, FAMILIES):
            weights = model.weights(tensor)
            if weights.ndim == 2:
                gains, cosines = alignment(weights, basis)
            else:   # the experts, one after another: each is a writer of its own
                parts = [alignment(expert, basis) for expert in weights]
                norms = np.array([np.linalg.norm(expert) for expert in weights])
                gains = np.sqrt((np.array([g for g, _ in parts]) ** 2 * norms[:, None] ** 2).sum(axis=0) / (norms ** 2).sum())
                cosines = np.stack([c for _, c in parts])
                report[tensor + " experts"] = [[int(e), round(float(parts[e][0][0]), 2)]
                                               for e in np.argsort([-g[0] for g, _ in parts])[:16]]
            chance, spread = gains[1:].mean(), gains[1:].std()
            strong = int((np.abs(cosines) > STRONG).sum())
            order = np.argsort(-np.abs(cosines), axis=None)[:64]
            report[tensor] = {"gain": float(gains[0]), "chance": float(chance), "deviations": float((gains[0] - chance) / spread),
                              "strong_columns": strong, "columns": int(cosines.size),
                              "top": [[*map(int, np.unravel_index(i, cosines.shape)), round(float(cosines.flat[i]), 3)]
                                      for i in order]}
            print(f"{layer:>5}   {family:10} {gains[0]:5.2f}   {chance:4.2f} ± {spread:4.2f}   {(gains[0] - chance) / spread:6.1f}   "
                  f"{strong:>7} / {cosines.size:<7}   {np.abs(cosines).max():8.3f}", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    out = WORK / f"writers-{path.stem}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"\n  by tensor: {out}")


# The edit --------------------------------------------------------------------------------------------------------

def q6_k_values(data):
    """Of Q6_K rows (llama.cpp's block_q6_K: 256 values in 16 groups of 16, as 6-bit integers, an int8 scale a
    group and an fp16 scale a block): the integers (rows, width) and each value's step, so that a value is
    step * (integer - 32)."""
    rows, blocks = data.shape[0], data.shape[1] // 210
    block = data.reshape(rows, blocks, 210)
    low, high = block[..., :128].reshape(rows, blocks, 2, 64), block[..., 128:192].reshape(rows, blocks, 2, 32)
    q = np.stack([(low[..., :32] & 15) | ((high & 3) << 4), (low[..., 32:] & 15) | (((high >> 2) & 3) << 4),
                  (low[..., :32] >> 4) | (((high >> 4) & 3) << 4), (low[..., 32:] >> 4) | (((high >> 6) & 3) << 4)], axis=3)
    scale = block[..., 208:210].copy().view("<f2").astype(np.float32) * block[..., 192:208].view(np.int8)
    return q.reshape(rows, blocks * 256), np.repeat(scale, 16, axis=-1).reshape(rows, blocks * 256)


def q6_k_bytes(data, q):
    """The rows with their integers replaced, their scales kept."""
    rows, blocks = data.shape[0], data.shape[1] // 210
    q = q.reshape(rows, blocks, 2, 4, 32)   # half of the block, quarter of the half, value
    low = np.concatenate([(q[..., 0, :] & 15) | ((q[..., 2, :] & 15) << 4),
                          (q[..., 1, :] & 15) | ((q[..., 3, :] & 15) << 4)], axis=-1)
    high = (q[..., 0, :] >> 4) | ((q[..., 1, :] >> 4) << 2) | ((q[..., 2, :] >> 4) << 4) | ((q[..., 3, :] >> 4) << 6)
    out = data.reshape(rows, blocks, 210).copy()
    out[..., :128], out[..., 128:192] = low.reshape(rows, blocks, 128), high.reshape(rows, blocks, 64)
    return out.reshape(data.shape)


def regrid(data, kind, target, columns):
    """The tensor's bytes with the columns' values rounded anew on the grid their blocks already have: the scales
    stay, and every other value keeps its bits."""
    if kind == Q6_K:
        q, step = q6_k_values(data)
        fitted = np.clip(np.rint(target[:, columns] / np.where(step[:, columns] == 0, 1, step[:, columns])), -32, 31) + 32
        q[:, columns] = np.where(step[:, columns] == 0, q[:, columns], fitted.astype(np.uint8))
        return q6_k_bytes(data, q)
    blocks = data.reshape(data.shape[0], -1, 34).copy()   # Q8_0: an fp16 scale, then 32 int8 values
    step = np.repeat(blocks[..., :2].copy().view("<f2").astype(np.float32), 32, axis=-1).reshape(target.shape)
    q = blocks[..., 2:].view(np.int8).reshape(target.shape).copy()
    fitted = np.clip(np.rint(target[:, columns] / np.where(step[:, columns] == 0, 1, step[:, columns])), -127, 127)
    q[:, columns] = np.where(step[:, columns] == 0, q[:, columns], fitted.astype(np.int8))
    blocks[..., 2:] = q.reshape(blocks.shape[0], -1, 32).view(np.uint8)
    return blocks.reshape(data.shape)


def plan(model, direction, args):
    """Each tensor to edit with its new bytes: (name, bytes, measures). The direction is taken out of the columns
    that write along it far more than chance (STRONG), or of every column with --all."""
    first, _, last = args.layers.partition("-")
    layers = range(int(first), int(last or first) + 1)
    families = args.families.split(",")
    if not set(families) <= set(EDITABLE) or not set(layers) <= set(LAYERS):
        sys.exit(f"Editable families: {', '.join(EDITABLE)}; layers 0 to 39.")
    for layer in layers:
        for _, name in model.writers(layer, families):
            tensor = model.tensors[name]
            if tensor.tensor_type not in (Q6_K, Q8_0):
                sys.exit(f"{name} is {tensor.tensor_type.name}: only Q6_K and Q8_0 are rewritten here.")
            weights = model.weights(name)
            read = direction @ weights
            cosines = np.abs(read) / np.maximum(np.linalg.norm(weights, axis=0), 1e-12)
            columns = np.arange(weights.shape[1]) if args.all else np.flatnonzero(cosines > STRONG)
            if not columns.size:
                continue
            target = weights.copy()
            target[:, columns] -= args.force * np.outer(direction, read[columns])
            data = regrid(np.asarray(tensor.data), tensor.tensor_type, target, columns)
            decoded = quants.dequantize(data, tensor.tensor_type)
            untouched = np.setdiff1d(np.arange(weights.shape[1]), columns)
            assert np.array_equal(decoded[:, untouched], weights[:, untouched]), f"{name}: a column not aimed at changed"
            yield name, data, {
                "format": tensor.tensor_type.name, "columns": [int(c) for c in columns] if not args.all else "all",
                "weights_changed": int((decoded != weights).sum()),
                "change": float(np.linalg.norm(decoded - weights) / np.linalg.norm(weights)),
                "writing_before": float(np.linalg.norm(read[columns]) / np.linalg.norm(weights[:, columns])),
                "writing_after": float(np.linalg.norm(direction @ decoded[:, columns]) / np.linalg.norm(weights[:, columns]))}


def show(name, measures):
    columns = measures["columns"]
    print(f"  {name:30} {measures['format']:5} {'all' if columns == 'all' else len(columns):>6} columns   "
          f"{measures['weights_changed']:>9} weights changed   tensor changed by {measures['change']:6.2%}   "
          f"cosine of these columns with the direction {measures['writing_before']:5.3f} → {measures['writing_after']:5.3f}", flush=True)


def dry_run(args):
    direction, _ = load_direction(args.direction)
    tensors = weights = 0
    for name, _, measures in plan(Model(model_path()), direction, args):
        show(name, measures)
        tensors, weights = tensors + 1, weights + measures["weights_changed"]
    print(f"\n  nothing written: {tensors} tensors and {weights:,} weights would change.")


def variant_path(name):
    source = model_path()
    return VARIANTS / f"{source.parent.name}-{name}" / source.name


def build(args):
    direction, direction_path = load_direction(args.direction)
    source, target = model_path(), variant_path(args.name)
    if target.exists():
        sys.exit(f"{target.parent} already exists.")
    target.parent.mkdir(parents=True)
    subprocess.run(["cp", "-c", str(source), str(target)], check=True)   # an APFS clone: no byte copied
    table = source.name.replace("00001-of", "00002-of")
    os.link(source.parent / table, target.parent / table)
    variant, edited = Model(target, "r+"), {}
    for name, data, measures in plan(Model(source), direction, args):
        show(name, measures)
        variant.tensors[name].data[...] = data
        edited[name] = measures
    variant.reader.data.flush()
    manifest = {"source": str(source), "direction": str(direction_path),
                "direction_sha256": hashlib.sha256(direction.tobytes()).hexdigest(),
                "layers": args.layers, "families": args.families, "force": args.force, "all": args.all,
                "tensors": edited}
    (target.parent / "edition.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"\n  {target}\n  {len(edited)} tensors rewritten in place in an APFS clone: only their blocks take more "
          f"room. Check it: python3 -I {sys.argv[0]} verify {args.name}")


def verify(name):
    target = variant_path(name)
    if not (target.parent / "edition.json").is_file():
        sys.exit(f"Variant not found: {target.parent}")
    manifest = json.loads((target.parent / "edition.json").read_text())
    expected = manifest["tensors"] if "tensors" in manifest else manifest["tenseurs"]   # French keys before Dec. 8
    source, variant = Model(manifest["source"]), Model(target)
    fields = lambda model: {f.name: f.contents() for f in model.reader.fields.values() if not f.name.startswith("GGUF.")}
    assert fields(source) == fields(variant), "the metadata differ"
    assert list(source.tensors) == list(variant.tensors), "the tensor lists differ"
    changed = []
    for tensor_name, tensor in source.tensors.items():
        other = variant.tensors[tensor_name]
        assert tensor.tensor_type == other.tensor_type and tensor.data.shape == other.data.shape, tensor_name
        a, b = tensor.data.reshape(-1), other.data.reshape(-1)
        if any(not np.array_equal(a[i:i + (64 << 20)], b[i:i + (64 << 20)]) for i in range(0, a.size, 64 << 20)):
            changed.append(tensor_name)
    assert sorted(changed) == sorted(expected), f"unexpected changed tensors: {set(changed) ^ set(expected)}"
    print(f"  {len(changed)} tensors changed, those of edition.json; the {len(source.tensors) - len(changed)} others and "
          "the metadata are identical")
    root = subprocess.run(["brew", "--prefix", "splash"], capture_output=True, text=True, check=True).stdout.strip() + "/libexec"
    check = ("import sys\nfrom install.local import prepare_local_model\n"
             "print('  Splash accepts the file:', prepare_local_model(sys.argv[1], draft=sys.argv[2]))")
    subprocess.run([f"{root}/python/bin/python3", "-s", "-P", "-c", check, str(target), str(DRAFT)],
                   env={**os.environ, "PYTHONPATH": root}, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("refusal")
    sub.add_argument("unsloth")
    sub.set_defaults(run=lambda args: refusal(args.unsloth))
    commands.add_parser("hesitation").set_defaults(run=lambda args: hesitation())
    sub = commands.add_parser("writers")
    sub.add_argument("direction")
    sub.set_defaults(run=lambda args: writers(args.direction))
    for command, run in (("dry-run", dry_run), ("build", build)):
        sub = commands.add_parser(command)
        if command == "build":
            sub.add_argument("name")
        sub.add_argument("direction")
        sub.add_argument("--layers", default="26-39")
        sub.add_argument("--families", default="mixer,shared")
        sub.add_argument("--force", type=float, default=1.0)
        sub.add_argument("--all", action="store_true")
        sub.set_defaults(run=run)
    sub = commands.add_parser("verify")
    sub.add_argument("name")
    sub.set_defaults(run=lambda args: verify(args.name))
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
