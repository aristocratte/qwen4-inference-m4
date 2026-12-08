#!/bin/bash
# Builds Splash's engine with two changes measured on this Mac, and packages it beside the Homebrew install:
# `qwen4 serve` and research/bench.sh launch it whenever $QWEN4_MODELS/splash-tuned is there. Nothing here loads a
# model. Needs Xcode (the Metal compiler).
#
#   install/splash-build.sh     after an install or a `brew upgrade splash`: builds the tag of the installed version
#   GROUP=4 install/splash-build.sh   a variant that reads prompts in groups of 4 chunks, as Homebrew's does, into
#                                     $QWEN4_MODELS/splash-tuned-g4, for comparing: SPLASH=…/splash-tuned-g4/splash
#
# Both changes are in the engine's memory plan; weights, kernels and sampling are untouched:
#   kPrefillGroupChunks 4 → 1             the prompt is read one 4096-token chunk at a time: its buffers shrink
#                                         from 1.24 GiB to 0.84 and the difference holds more experts in memory
#   minimumWorkingSetMarginBytes 1 → 0.5 GiB   the margin Splash keeps under the Metal limit, also given to experts
# UD-IQ2_XXS, 128K context, Claude Code open (6 Dec 2026): 61 % of the experts in memory instead of 50 %,
# writing 47.9 → 53.0 tok/s (4 runs each), reading 450 → 443 tok/s, no swap. To go back: rm -rf $QWEN4_MODELS/splash-tuned
set -euo pipefail
DATA="${QWEN4_MODELS:-$HOME/models}"
SRC="${SPLASH_SRC:-$DATA/splash-src}"
GROUP="${GROUP:-1}"   # prompt chunks read per expert load: 1 frees 400 MiB for experts, 4 reads experts 4x less
case $GROUP in 1|2|4) ;; *) echo "✗ GROUP is 1, 2 or 4" >&2; exit 1 ;; esac
DEST="$DATA/splash-tuned$([ "$GROUP" = 1 ] || echo "-g$GROUP")"
VERSION=$(brew list --versions splash | awk '{print $2}')
BREW="$(brew --prefix splash)/libexec"
[ -n "$VERSION" ] || { echo "✗ Splash is not installed: brew install incoai/tap/splash" >&2; exit 1; }

[ -d "$SRC/.git" ] || git clone --quiet https://github.com/incoai/splash.git "$SRC"
git -C "$SRC" fetch --quiet --tags
git -C "$SRC" checkout --quiet --force "$VERSION"
patch_line() { # file old new: fails if the line is not there, so a new version cannot be built half-changed
  grep -qF "$2" "$SRC/$1" || { echo "✗ $1: '$2' not found in Splash $VERSION, the change needs a new look" >&2; exit 1; }
  OLD="$2" NEW="$3" perl -pi -e 's/\Q$ENV{OLD}\E/$ENV{NEW}/' "$SRC/$1"   # literal text, not a pattern
  grep -qF "$3" "$SRC/$1" || { echo "✗ $1: replacement not applied" >&2; exit 1; }
}
[ "$GROUP" = 4 ] || patch_line runtime/model/RuntimeArenas.hpp 'kPrefillGroupChunks = 4;' "kPrefillGroupChunks = $GROUP;"
patch_line runtime/engine/MemoryPlan.hpp 'minimumWorkingSetMarginBytes = 1 * kGiB;' 'minimumWorkingSetMarginBytes = kGiB / 2;'

echo "Building Splash $VERSION with the two changes (a few minutes)…"
make -C "$SRC" -j8 > "$SRC/build.log" 2>&1 || { tail -20 "$SRC/build.log" >&2; exit 1; }

rm -rf "$DEST.new"
cp -cR "$BREW" "$DEST.new"     # APFS clone of the Homebrew package: no disk space taken
cp "$SRC/build/splash" "$SRC/build/splash.metallib" "$SRC/build/host-step.metallib" "$DEST.new/engine/"
printf '#!/bin/sh\nexport PYTHONDONTWRITEBYTECODE=1\nexec "%s/python/bin/python3" -s -u "%s/install/launcher.py" "$@"\n' \
  "$DEST" "$DEST" > "$DEST.new/splash"
chmod +x "$DEST.new/splash"
echo "$VERSION" > "$DEST.new/VERSION"
rm -rf "$DEST" && mv "$DEST.new" "$DEST"
echo "✓ $DEST/splash ($VERSION)"
