"""Unsloth's Qwen4-35B-A3B UD-IQ2_XXS with SC117's 78 abliterated tensors copied in, byte for byte.

SC117 edited only the residual-stream writers of layers 8-33 (ssm_out/attn_output, ffn_down_shexp, ffn_down_exps)
and left the 834 other tensors identical to Unsloth's. This copies those 78 tensors, with their own quantization
types, from SC117's UD-IQ2_XS first file into Unsloth's UD-IQ2_XXS first file, and keeps everything else (metadata,
tensor order, other tensors) from Unsloth. No model is loaded. `qwen4 model UD-IQ2_XXS` runs it and checks the result.

    python -I transplant.py build  --unsloth U.gguf --abliterated A.gguf --out OUT.gguf
    python -I transplant.py verify --unsloth U.gguf --abliterated A.gguf --out OUT.gguf

Needs gguf==0.19.0 and numpy (the installer puts them in QWEN4_MODELS/venv-tools).
"""
import argparse
import os
import re
from pathlib import Path

import gguf
import numpy as np

WRITER = re.compile(r"blk\.(\d+)\.(attn_output|ssm_out|ffn_down_shexp|ffn_down_exps)\.weight$")
CHUNK = 64 << 20


def edited(name: str) -> bool:
    match = WRITER.match(name)
    return bool(match) and 8 <= int(match.group(1)) <= 33


def field_value(reader, key):
    field = reader.fields.get(key)
    return None if field is None else field.contents()


def same_bytes(a: np.ndarray, b: np.ndarray) -> bool:
    a, b = a.reshape(-1).view(np.uint8), b.reshape(-1).view(np.uint8)
    return a.size == b.size and all(np.array_equal(a[i:i + CHUNK], b[i:i + CHUNK]) for i in range(0, a.size, CHUNK))


def open_sources(unsloth: Path, abliterated: Path):
    u, a = gguf.GGUFReader(unsloth, "r"), gguf.GGUFReader(abliterated, "r")
    ut, at = {t.name: t for t in u.tensors}, {t.name: t for t in a.tensors}
    names = {t.name for t in u.tensors if edited(t.name)}
    if len(names) != 78:
        raise SystemExit(f"78 edited tensors expected, found {len(names)}: not the files this was written for")
    for name in names:
        if name not in at or list(at[name].shape) != list(ut[name].shape):
            raise SystemExit(f"shape mismatch on {name}")
    return u, ut, at, names


def build(unsloth: Path, abliterated: Path, out: Path) -> None:
    u, ut, at, names = open_sources(unsloth, abliterated)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    writer = gguf.GGUFWriter(tmp, arch=field_value(u, gguf.Keys.General.ARCHITECTURE), endianess=u.endianess)
    alignment = field_value(u, gguf.Keys.General.ALIGNMENT)
    if alignment is not None:
        writer.data_alignment = alignment
    for field in u.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

    sources = [at[t.name] if t.name in names else t for t in u.tensors]
    for t in sources:
        writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    total, done, shown = sum(int(t.n_bytes) for t in sources), 0, 0
    for t in sources:
        writer.write_tensor_data(t.data, tensor_endianess=u.endianess)
        done += int(t.n_bytes)
        if done * 10 // total > shown:
            shown = done * 10 // total
            print(f"writing {shown * 10} %", flush=True)
    writer.close()
    os.replace(tmp, out)
    print(f"{out.name}: {out.stat().st_size / 2**30:.2f} GiB", flush=True)


def verify(unsloth: Path, abliterated: Path, out: Path) -> None:
    u, ut, at, names = open_sources(unsloth, abliterated)
    o = gguf.GGUFReader(out, "r")
    meta_u = {f.name: f.contents() for f in u.fields.values() if not f.name.startswith("GGUF.")}
    meta_o = {f.name: f.contents() for f in o.fields.values() if not f.name.startswith("GGUF.")}
    assert meta_u == meta_o, "metadata differs from Unsloth's"
    assert [t.name for t in o.tensors] == [t.name for t in u.tensors], "tensor list or order differs"
    for t in o.tensors:
        src = at[t.name] if t.name in names else ut[t.name]
        assert t.tensor_type == src.tensor_type and same_bytes(t.data, src.data), f"{t.name} differs from its source"
    same_type = [n for n in names if ut[n].tensor_type == at[n].tensor_type]
    changed = sum(not same_bytes(ut[n].data, at[n].data) for n in same_type)
    print(f"{len(names)} tensors identical to SC117's, {len(o.tensors) - len(names)} to Unsloth's, same metadata; "
          f"{changed}/{len(same_type)} same-type edited tensors differ from Unsloth's")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("action", choices=("build", "verify"))
    parser.add_argument("--unsloth", type=Path, required=True, help="Unsloth's UD-IQ2_XXS first file")
    parser.add_argument("--abliterated", type=Path, required=True, help="SC117's UD-IQ2_XS first file")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (build if args.action == "build" else verify)(args.unsloth, args.abliterated, args.out)
