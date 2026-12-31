#!/usr/bin/env bash
# Prepare the sources of cy-mmcv and cy-mmdeploy in packaging/sources, where uv.lock expects them.
# With a directory as argument, also build their wheels into it. Needs curl, Git and uv.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
output=${1:+$(mkdir -p "$1" && cd "$1" && pwd)}
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT; cd "$work"

MMCV_URL=https://files.pythonhosted.org/packages/f3/75/c41230c08781de8bc3206e244e44c3eab8a4bfaad3878891082067042a7d/onedl_mmcv-2.3.6.tar.gz
curl -fsSL --retry 4 -o mmcv.tar.gz "$MMCV_URL"
echo "8704978a3d492b15cc058742ac3165bd1bcc2dd20678da9ed39e0da3048e3045  mmcv.tar.gz" | sha256sum -c
tar xf mmcv.tar.gz
uv run --no-project --python 3.12 "$here/mmcv/repackage.py" onedl_mmcv-2.3.6

git init -q mmdeploy; cd mmdeploy
git fetch -q --depth 1 https://github.com/VBTI-development/onedl-mmdeploy 02fe69824b33b1321d8abe07a0ce854fd84fbdbd
git checkout -q FETCH_HEAD
git apply "$here"/patches/*.patch
mkdir mmdeploy/configs && cp -r configs/_base_ configs/mmdet mmdeploy/configs/
printf '# Modified by cy-mmdet: added the configs.\nrecursive-include mmdeploy/configs *.py\n' >> MANIFEST.in
cp "$here"/mmdeploy/{pyproject.toml,README.md,LICENSE-THIRD-PARTY} .
rm -rf .git; cd "$here"

rm -rf "$here/sources"; mkdir "$here/sources"
mv "$work/onedl_mmcv-2.3.6" "$here/sources/cy-mmcv"
mv "$work/mmdeploy" "$here/sources/cy-mmdeploy"
if [ -n "$output" ]; then
  # Without torch in the build environment, setup.py skips the optional graph optimizer.
  for package in cy-mmcv cy-mmdeploy; do uv build --wheel "$here/sources/$package" --out-dir "$output"; done
fi
