#!/bin/bash
# TPMS Designer - one-time setup on macOS.
#
# Usage (from Terminal, inside the TPMSDesigner folder):
#   chmod +x setup_mac.sh
#   ./setup_mac.sh 3.12            # Fusion's Python version, from the CheckPython script
#   ./setup_mac.sh 3.12 x86_64     # optional 2nd argument: Fusion's machine type if it differs
#
# What it does:
#   1. Creates a private Python environment (.venv) for running the tests on your Mac
#   2. Runs the 5 maths tests
#   3. Downloads numpy + scikit-image built for FUSION's Python into ./lib
set -euo pipefail
cd "$(dirname "$0")"

FUSION_PY="${1:-}"
ARCH="${2:-$(uname -m)}"                       # arm64 (Apple Silicon) or x86_64 (Intel)

if [[ ! "$FUSION_PY" =~ ^3\.[0-9]+$ ]]; then
  echo "Usage: ./setup_mac.sh <Fusion Python version, e.g. 3.12> [arm64|x86_64]"
  echo "Run the CheckPython script in Fusion first to get the version."
  exit 1
fi
if [[ "$ARCH" != "arm64" && "$ARCH" != "x86_64" ]]; then
  echo "Machine type must be arm64 or x86_64 (got '$ARCH')."
  exit 1
fi

MAC_MAJOR="$(sw_vers -productVersion | cut -d. -f1)"   # e.g. 14 for Sonoma
PLATFORM="macosx_${MAC_MAJOR}_0_${ARCH}"

echo "==> Fusion Python $FUSION_PY | platform $PLATFORM"

# --- 1. Test environment ---------------------------------------------------
if ! command -v python3 >/dev/null; then
  echo "python3 not found. Install it from https://www.python.org/downloads/ and run again."
  exit 1
fi
if [[ ! -d .venv ]]; then
  echo "==> Creating test environment (.venv)"
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip
python -m pip install --quiet numpy scikit-image pytest matplotlib pyamg

# --- 2. Maths tests --------------------------------------------------------
echo "==> Running tests"
python -m pytest -q tests -p no:warnings

# --- 3. Libraries for Fusion -------------------------------------------------
echo "==> Downloading numpy, scikit-image and pyamg for Fusion into ./lib"
rm -rf lib
python -m pip install --quiet --target lib \
  --python-version "$FUSION_PY" --platform "$PLATFORM" \
  --only-binary=:all: numpy scikit-image pyamg

# Files fetched from the internet can carry macOS's quarantine flag,
# which can stop Fusion loading the compiled parts of numpy.
xattr -dr com.apple.quarantine . 2>/dev/null || true

# If your Mac's Python matches Fusion's, prove the bundled copy imports.
LOCAL_PY="$(python -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
if [[ "$LOCAL_PY" == "$FUSION_PY" && "$ARCH" == "$(uname -m)" ]]; then
  echo "==> Checking the bundled libraries import"
  LIBDIR="$PWD/lib"
  (cd /tmp && python -I -c \
    "import sys; sys.path.insert(0, '$LIBDIR'); import numpy, skimage.measure; print('numpy', numpy.__version__, '| scikit-image', skimage.__version__, '| from', numpy.__file__)")
fi

deactivate
echo
echo "Done. lib/ is $(du -sh lib | cut -f1)."
echo "Next: in Fusion, Utilities > Add-Ins > Scripts and Add-Ins > Add-Ins tab > + > select this folder > Run."
