#!/usr/bin/env bash
# Build cy-mmcv-cu118. Run inside pytorch/manylinux2_28-builder:cuda11.8, writing to /out.
set -euo pipefail
VERSION=2.2.0
SHA256=ac479247e808d8802f89eadf04d4118de86bdfe81361ec5aed0cc1bf731c67c9
URL=https://files.pythonhosted.org/packages/e9/a2/57a733e7e84985a8a0e3101dfb8170fc9db92435c16afad253069ae3f9df/mmcv-$VERSION.tar.gz
source "$(dirname "$0")/environment.sh"
curl -fsSL --retry 4 -o mmcv.tar.gz "$URL"
echo "$SHA256  mmcv.tar.gz" | sha256sum -c
tar xf mmcv.tar.gz && cd "mmcv-$VERSION"
grep -q "name='mmcv' if" setup.py
sed -i "s/name='mmcv' if/name='cy-mmcv-cu118' if/" setup.py
# The stock mmengine would overwrite the files of the maintained fork.
grep -q '^mmengine>=0.3.0$' requirements/runtime.txt
sed -i 's/^mmengine>=0.3.0$/onedl-mmengine>=0.10.12/' requirements/runtime.txt
export MMCV_WITH_OPS=1 FORCE_CUDA=1 MAX_JOBS=${MAX_JOBS:-$(nproc)}
# From GTX 10 to RTX 40. CUDA 11.8 cannot target newer cards.
export TORCH_CUDA_ARCH_LIST="6.0;7.0;7.5;8.0;8.6;8.9;9.0"
pip wheel . --no-deps --no-build-isolation -w /tmp/raw
repair /tmp/raw/*.whl
