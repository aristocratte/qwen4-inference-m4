"""The model files: what each quant is, where it comes from, and how it gets onto this Mac.

    qwen4 model                     the quants, which ones are installed, which one `qwen4 serve` runs
    qwen4 model UD-IQ2_XS           installs it if needed, checks it with Splash, makes it the one served
    qwen4 model --remove UD-Q2_K_XL deletes its files (the shared n-gram table stays while a quant uses it)

Every file is pinned to the Hugging Face revision measured in this repo and checked by SHA-256. UD-IQ2_XXS is not
published as such: it is assembled here from Unsloth's UD-IQ2_XXS and SC117's abliterated tensors (transplant.py),
and the result is checked against the SHA-256 of the file that was measured.

Files live in QWEN4_MODELS (default ~/models). Run a model from the internal SSD: Splash reads experts from the file
while it writes, and an external USB disk halves the speed. QWEN4_ARCHIVE=/Volumes/Disk/Qwen4 keeps one quant inside:
the others are moved there (copied, compared byte for byte, then removed) and come back from there, not the network.
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Optional

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("QWEN4_MODELS") or Path.home() / "models")
ROOT = DATA / "Qwen4-35B-A3B-abliterated-GGUF"
ACTIVE = ROOT / "active"                 # link to the folder of the quant `qwen4 serve` runs
DRAFT = DATA / "Qwen4-35B-A3B-Dflash2"   # Splash decodes every token with this DFlash2 draft
SOURCES = DATA / "sources"               # files downloaded only to assemble the transplant
VENV = DATA / "venv-tools"               # Python with gguf and numpy, for transplant.py
ARCHIVE = Path(os.environ["QWEN4_ARCHIVE"]) if os.environ.get("QWEN4_ARCHIVE") else None
KEEP_FREE = 8 * 10**9                    # disk left free afterwards: macOS swap and Splash's cache live there

Report = Callable[..., None]   # report(kind, **data): "step" text, "progress" done/total/rate, "log" line
CHILDREN: list = []            # curl and build processes running, stopped if the installer is left midway


@dataclasses.dataclass(frozen=True)
class Remote:
    """One file on Hugging Face, at a fixed revision."""
    repo: str
    revision: str
    path: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.path}"

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]


SC117 = ("SC117/Qwen4-35B-A3B-abliterated-UD-GGUF", "e37cb4dda0a125f1c3e62d882235c7513ee670f6")
UNSLOTH = ("unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c")
DRAFT_REPO = ("RadixArk/Qwen4-35B-A3B-Dflash2", "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8")

# The second file of every quant is the same n-gram table, which Splash reads from the SSD: one copy, hard-linked.
TABLE = Remote(*SC117, "UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00002-of-00002.gguf", 11520258240,
               "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
DRAFT_FILES = (
    Remote(*DRAFT_REPO, "config.json", 2072, "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"),
    Remote(*DRAFT_REPO, "model.safetensors", 790326352,
           "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"),
)
UNSLOTH_IQ2_XXS = Remote(*UNSLOTH, "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", 11876524128,
                         "514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295")
SC117_IQ2_XS = Remote(*SC117, "UD-IQ2_XS/Qwen4-35B-A3B-abliterated-UD-IQ2_XS-00001-of-00002.gguf", 12954108000,
                      "6a87c51d3d7480882821c2afeceff9df9791484526e0caacbc729d20dc4087bb")


@dataclasses.dataclass(frozen=True)
class Quant:
    name: str
    writing: str          # measured on a MacBook Pro M4 16 GB, 128K context, internal SSD
    kld: float            # Unsloth's published KL divergence to the full model, lower is closer
    size: int             # first file
    sha256: str
    download: Optional[Remote] = None   # None: assembled by transplant.py
    folder_suffix: str = ""

    @property
    def folder(self) -> Path:
        return ROOT / (self.name + self.folder_suffix)

    @property
    def first(self) -> Path:
        return self.folder / f"Qwen4-35B-A3B-abliterated-{self.name}-00001-of-00002.gguf"

    @property
    def table(self) -> Path:
        return self.folder / f"Qwen4-35B-A3B-abliterated-{self.name}-00002-of-00002.gguf"

    @property
    def assembled(self) -> bool:
        return self.download is None

    def installed(self) -> bool:
        return self.first.is_file() and self.first.stat().st_size == self.size and self.table.is_file()

    def archived(self) -> Optional[Path]:
        if ARCHIVE is None:
            return None
        path = ARCHIVE / self.first.relative_to(ROOT)
        return path if path.is_file() else None


QUANTS = (
    Quant("UD-IQ2_XXS", "54 tok/s", 0.194, 12144959584,
          "f2237481c9a06245f41129b0a06f2729b5fa6404fd2a17e089bca61fb34ecc96", folder_suffix="-transplant"),
    Quant("UD-IQ2_XS", "44-47 tok/s", 0.162, SC117_IQ2_XS.size, SC117_IQ2_XS.sha256, SC117_IQ2_XS),
    Quant("UD-Q2_K_XL", "33-34 tok/s", 0.093, 16161538144,
          "3ab905d27f14f94ec895c537f969e1989ec7c5901967f9047c24c5a74399ad13",
          Remote(*SC117, "UD-Q2_K_XL/Qwen4-35B-A3B-abliterated-UD-Q2_K_XL-00001-of-00002.gguf", 16161538144,
                 "3ab905d27f14f94ec895c537f969e1989ec7c5901967f9047c24c5a74399ad13")),
    Quant("UD-Q3_K_XL", "25-26 tok/s", 0.057, 19360743520,
          "bf31f8e2b48fc6776471413c2d23ce49f23de60d65439616440051ebdafd6d4e",
          Remote(*SC117, "UD-Q3_K_XL/Qwen4-35B-A3B-abliterated-UD-Q3_K_XL-00001-of-00002.gguf", 19360743520,
                 "bf31f8e2b48fc6776471413c2d23ce49f23de60d65439616440051ebdafd6d4e")),
)
BY_NAME = {q.name: q for q in QUANTS}


class InstallError(Exception):
    pass


def quiet(kind, **data):
    pass


def gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB"


def free_bytes() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(DATA).free


def active() -> Optional[Quant]:
    """The quant `qwen4 serve` runs: the linked one, else the only one installed."""
    if ACTIVE.is_symlink():
        target = os.readlink(ACTIVE)
        found = [q for q in QUANTS if q.folder.name == Path(target).name and q.installed()]
        if found:
            return found[0]
    installed = [q for q in QUANTS if q.installed()]
    return installed[0] if len(installed) == 1 else None


def set_active(quant: Quant) -> None:
    tmp = ROOT / ".active.tmp"
    if tmp.is_symlink():
        tmp.unlink()
    tmp.symlink_to(quant.folder.name)
    os.replace(tmp, ACTIVE)


def sha256_of(path: Path, report: Report = quiet) -> str:
    digest, total, done = hashlib.sha256(), path.stat().st_size, 0
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 << 20), b""):
            digest.update(block)
            done += len(block)
            if done % (512 << 20) < len(block):
                report("progress", done=done, total=total, rate=None)
    return digest.hexdigest()


def fetch(remote: Remote, dest: Path, report: Report = quiet) -> None:
    """Downloads to dest.part with resume through network drops, checks size and SHA-256, then renames."""
    if dest.is_file() and dest.stat().st_size == remote.size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    report("step", text=f"Downloading {remote.name} ({gb(remote.size)})")
    for attempt in range(1, 31):
        start = part.stat().st_size if part.exists() else 0
        if start >= remote.size:
            break
        curl = subprocess.Popen(["curl", "--fail", "--location", "--silent", "--show-error", "--continue-at", "-",
                                 "--output", str(part), remote.url], stderr=subprocess.PIPE, text=True)
        CHILDREN.append(curl)
        last, last_t = start, time.time()
        while curl.poll() is None:
            time.sleep(0.5)
            now, now_t = (part.stat().st_size if part.exists() else 0), time.time()
            report("progress", done=now, total=remote.size, rate=(now - last) / (now_t - last_t))
            last, last_t = now, now_t
        CHILDREN.remove(curl)
        if curl.returncode != 0:
            report("log", line=f"curl stopped ({curl.stderr.read().strip()}), retrying in {min(60, 5 * attempt)} s")
            time.sleep(min(60, 5 * attempt))
    if not part.exists() or part.stat().st_size != remote.size:
        raise InstallError(f"{remote.name}: download incomplete, run again to resume")
    report("step", text=f"Checking {remote.name}")
    if sha256_of(part, report) != remote.sha256:
        part.unlink()
        raise InstallError(f"{remote.name}: SHA-256 mismatch, the partial file was deleted")
    os.replace(part, dest)


def copy_checked(src: Path, dest: Path, report: Report = quiet) -> None:
    report("step", text=f"Copying {src.name} ({gb(src.stat().st_size)})")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    shutil.copyfile(src, part)
    if not filecmp_equal(src, part):
        part.unlink()
        raise InstallError(f"the copy of {src} differs from it: nothing was removed")
    os.replace(part, dest)


def stop_children() -> None:
    for child in list(CHILDREN):
        child.terminate()


def filecmp_equal(a: Path, b: Path) -> bool:
    return subprocess.run(["cmp", "-s", str(a), str(b)]).returncode == 0


def ensure_table(quant: Quant, report: Report = quiet) -> None:
    """The n-gram table, as a hard link to the copy another quant already has, else downloaded."""
    if quant.table.is_file():
        return
    quant.folder.mkdir(parents=True, exist_ok=True)
    existing = next((q.table for q in QUANTS if q.table.is_file() and q.table.stat().st_size == TABLE.size), None)
    if existing is None and SOURCES.joinpath(TABLE.name).is_file():
        existing = SOURCES / TABLE.name
    if existing is not None:
        os.link(existing, quant.table)
        return
    fetch(TABLE, quant.table, report)


def ensure_draft(report: Report = quiet) -> None:
    for remote in DRAFT_FILES:
        fetch(remote, DRAFT / remote.path, report)


def ensure_venv(report: Report = quiet) -> Path:
    python = VENV / "bin" / "python"
    if not python.exists():
        report("step", text="Creating the Python environment for the transplant (gguf, numpy)")
        run([sys.executable, "-m", "venv", str(VENV)], report)
    if subprocess.run([str(python), "-c", "import gguf, numpy"], capture_output=True).returncode != 0:
        run([str(python), "-m", "pip", "install", "--quiet", "gguf==0.19.0", "numpy"], report)
    return python


def run(command: list, report: Report = quiet) -> None:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    CHILDREN.append(process)
    for line in process.stdout:
        report("log", line=line.rstrip())
    process.wait()
    CHILDREN.remove(process)
    if process.returncode != 0:
        raise InstallError(f"{Path(command[0]).name} failed (exit {process.returncode})")


def needed_bytes(quant: Quant) -> int:
    """Disk this install takes at its peak, beyond what is already here."""
    if quant.installed():
        return 0
    need = 0 if any(q.table.is_file() for q in QUANTS) else TABLE.size
    if not quant.assembled:
        return need + (0 if quant.archived() else quant.size)
    sources = UNSLOTH_IQ2_XXS.size + (0 if BY_NAME["UD-IQ2_XS"].installed() else SC117_IQ2_XS.size)
    return need + quant.size + (0 if quant.archived() else sources)


def download_bytes(quant: Quant) -> int:
    if quant.installed() or quant.archived():
        return 0
    table = 0 if any(q.table.is_file() for q in QUANTS) else TABLE.size
    if not quant.assembled:
        return table + quant.size
    return table + UNSLOTH_IQ2_XXS.size + (0 if BY_NAME["UD-IQ2_XS"].installed() else SC117_IQ2_XS.size)


def install(quant: Quant, report: Report = quiet) -> None:
    """Puts the quant's two files on the internal disk, checked. Leaves other quants and the active link alone."""
    if quant.installed():
        return
    if free_bytes() - needed_bytes(quant) < KEEP_FREE:
        raise InstallError(f"not enough disk: {gb(free_bytes())} free, {quant.name} needs {gb(needed_bytes(quant))} "
                           f"and {gb(KEEP_FREE)} must stay free")
    ensure_table(quant, report)
    if quant.archived():
        copy_checked(quant.archived(), quant.first, report)
    elif not quant.assembled:
        fetch(quant.download, quant.first, report)
    else:
        assemble(quant, report)


def assemble(quant: Quant, report: Report = quiet) -> None:
    """UD-IQ2_XXS: Unsloth's file with SC117's 78 abliterated tensors copied in, then checked against the
    SHA-256 of the file that was measured. The downloads made only for it are deleted afterwards."""
    sc117 = BY_NAME["UD-IQ2_XS"]
    unsloth = SOURCES / UNSLOTH_IQ2_XXS.name
    edited = sc117.first if sc117.installed() else SOURCES / SC117_IQ2_XS.name
    fetch(UNSLOTH_IQ2_XXS, unsloth, report)
    if edited != sc117.first:
        fetch(SC117_IQ2_XS, edited, report)
    python = ensure_venv(report)
    report("step", text=f"Assembling {quant.name} (writes {gb(quant.size)}, no model is loaded)")
    run([str(python), "-I", str(HERE / "transplant.py"), "build", "--unsloth", str(unsloth), "--abliterated",
         str(edited), "--out", str(quant.first)], report)
    report("step", text=f"Checking {quant.first.name}")
    if sha256_of(quant.first, report) != quant.sha256:
        quant.first.unlink()
        raise InstallError("the assembled file does not match the measured one: deleted (report it as an issue)")
    for source in {unsloth, SOURCES / SC117_IQ2_XS.name}:
        if source.is_file():
            source.unlink()


def splash_check(quant: Quant, report: Report = quiet) -> None:
    """Splash's own check that it can run these files: headers and digests, no weight is loaded."""
    report("step", text=f"Checking that Splash accepts {quant.name}")
    prefix = subprocess.run(["brew", "--prefix", "splash"], capture_output=True, text=True).stdout.strip()
    python = Path(prefix) / "libexec" / "python" / "bin" / "python3"
    if not python.exists():
        raise InstallError("Splash is not installed (brew install incoai/tap/splash)")
    code = ("import sys\nfrom install.local import ModelError, prepare_local_model\n"
            "try:\n    print('ready:', prepare_local_model(sys.argv[1], draft=sys.argv[2]))\n"
            "except ModelError as error:\n    print('refused:', error)\n    sys.exit(1)\n")
    env = dict(os.environ, PYTHONPATH=str(Path(prefix) / "libexec"))
    process = subprocess.run([str(python), "-s", "-P", "-c", code, str(quant.first), str(DRAFT)], env=env,
                             capture_output=True, text=True)
    for line in (process.stdout + process.stderr).splitlines():
        report("log", line=line)
    if process.returncode != 0:
        raise InstallError(f"Splash refused {quant.first.name}")


def archive_others(keep: Quant, report: Report = quiet) -> None:
    """With QWEN4_ARCHIVE: every other installed quant moves there, removed here only once its copy is identical."""
    for quant in QUANTS:
        if quant is keep or not quant.installed() or ARCHIVE is None:
            continue
        dest = ARCHIVE / quant.first.relative_to(ROOT)
        if not dest.is_file():
            copy_checked(quant.first, dest, report)
        table = dest.with_name(quant.table.name)
        if not table.is_file():
            other = next((p for p in ARCHIVE.glob("*/*-00002-of-00002.gguf") if filecmp_equal(p, quant.table)), None)
            if other:
                os.link(other, table)
            else:
                copy_checked(quant.table, table, report)
        remove(quant)


def remove(quant: Quant) -> None:
    for path in (quant.first, quant.table):
        if path.exists():
            path.unlink()
    if quant.folder.is_dir() and not any(quant.folder.iterdir()):
        quant.folder.rmdir()


def use(quant: Quant, report: Report = quiet) -> None:
    """Install if needed, check with Splash, make it the one served (and archive the others with QWEN4_ARCHIVE)."""
    ensure_draft(report)
    install(quant, report)
    splash_check(quant, report)
    set_active(quant)
    archive_others(quant, report)


# --- command line ---------------------------------------------------------------------------------

def printer(kind, **data):
    if kind == "step":
        print(data["text"], flush=True)
    elif kind == "log":
        print("  " + data["line"], flush=True)
    elif kind == "progress" and sys.stdout.isatty():
        rate = f"  {data['rate'] / 1e6:5.1f} MB/s" if data.get("rate") else ""
        end = "\n" if data["done"] >= data["total"] else ""
        print(f"\r  {data['done'] / data['total']:6.1%} of {gb(data['total'])}{rate}", end=end, flush=True)


def listing() -> None:
    current = active()
    print(f"{'':2}{'Quant':12}{'Writing':14}{'KLD':>7}  {'First file':>11}  State")
    for q in QUANTS:
        state = "served" if q is current else "installed" if q.installed() else \
            "in archive" if q.archived() else f"download {gb(download_bytes(q))}"
        mark = "›" if q is current else " "
        print(f"{mark} {q.name:12}{q.writing:14}{q.kld:7.3f}  {gb(q.size):>11}  {state}")
    print(f"\n{gb(free_bytes())} free in {DATA}")


def main(args: list) -> int:
    if args == ["--served-file"]:   # for qwen4 serve
        current = active()
        if current is None:
            return 1
        print(current.first)
        return 0
    names = [a for a in args if not a.startswith("-")]
    if not names:
        listing()
        return 0
    if len(names) != 1 or names[0] not in BY_NAME:
        print(f"Unknown quant: {' '.join(names)} (one of {', '.join(BY_NAME)})")
        return 2
    quant = BY_NAME[names[0]]
    try:
        if "--remove" in args:
            if quant is active():
                print(f"{quant.name} is the one served: choose another first (qwen4 model NAME)")
                return 1
            remove(quant)
            print(f"{quant.name} removed")
            return 0
        use(quant, printer)
    except InstallError as error:
        print(f"✗ {error}")
        return 1
    print(f"✓ {quant.name} is the one `qwen4 serve` runs")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
