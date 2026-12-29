#!/usr/bin/env bash
# Build the pure Python wheels cy-mmcv and cy-mmdeploy into the given directory. Needs uv.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"; output=$(cd "$1" && pwd)
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT; cd "$work"

MMCV_URL=https://files.pythonhosted.org/packages/f3/75/c41230c08781de8bc3206e244e44c3eab8a4bfaad3878891082067042a7d/onedl_mmcv-2.3.6.tar.gz
curl -fsSL --retry 4 -o mmcv.tar.gz "$MMCV_URL"
echo "8704978a3d492b15cc058742ac3165bd1bcc2dd20678da9ed39e0da3048e3045  mmcv.tar.gz" | sha256sum -c
tar xf mmcv.tar.gz
python3 "$here/mmcv/repackage.py" onedl_mmcv-2.3.6
uv build --wheel onedl_mmcv-2.3.6 --out-dir "$output"

git init -q mmdeploy; cd mmdeploy
git fetch -q --depth 1 https://github.com/VBTI-development/onedl-mmdeploy 02fe69824b33b1321d8abe07a0ce854fd84fbdbd
git checkout -q FETCH_HEAD
git apply "$here"/patches/*.patch
mkdir mmdeploy/configs && cp -r configs/_base_ configs/mmdet mmdeploy/configs/
echo 'recursive-include mmdeploy/configs *.py' >> MANIFEST.in
grep -q '^name = "onedl-mmdeploy"' pyproject.toml
sed -i 's/^name = "onedl-mmdeploy"/name = "cy-mmdeploy"/' pyproject.toml
grep -q '^requires-python' pyproject.toml
sed -i 's/^requires-python.*/requires-python = ">=3.12"/' pyproject.toml
# Without torch in the build environment, setup.py skips the optional graph optimizer.
uv build --wheel . --out-dir "$output"
