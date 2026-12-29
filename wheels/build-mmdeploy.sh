#!/usr/bin/env bash
# Build cy-mmdeploy-cu118: MMDeploy with its TensorRT plugin and detection configs.
# Run inside pytorch/manylinux2_28-builder:cuda11.8, writing to /out.
set -euo pipefail
COMMIT=02fe69824b33b1321d8abe07a0ce854fd84fbdbd
TENSORRT=10.13.0
source "$(dirname "$0")/environment.sh"
if [ ! -f "${TENSORRT_WHEEL:=/tmp/src/tensorrt.whl}" ]; then
  curl -fsSL --retry 4 -o "$TENSORRT_WHEEL" "https://pypi.nvidia.com/tensorrt-cu11-libs/tensorrt_cu11_libs-$TENSORRT.35-py2.py3-none-manylinux_2_28_x86_64.whl"
fi
sdk=/tmp/src/tensorrt; mkdir -p $sdk/lib
fetch headers https://github.com/NVIDIA/TensorRT refs/tags/v$TENSORRT
git -C headers remote add origin https://github.com/NVIDIA/TensorRT
git -C headers config remote.origin.promisor true
git -C headers checkout -q FETCH_HEAD -- include
mv headers/include $sdk/include
python - "$TENSORRT_WHEEL" $sdk/lib <<'P'
import pathlib, shutil, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as wheel:
    for name in ("libnvinfer.so", "libnvinfer_plugin.so"):
        member = next(n for n in wheel.namelist() if n.endswith("/" + name + ".10"))
        target = pathlib.Path(sys.argv[2], name + ".10")
        with wheel.open(member) as source, target.open("wb") as output:
            shutil.copyfileobj(source, output)
        target.with_name(name).symlink_to(target.name)
P
fetch mmdeploy https://github.com/VBTI-development/onedl-mmdeploy $COMMIT
cd mmdeploy
git remote add origin https://github.com/VBTI-development/onedl-mmdeploy
git config remote.origin.promisor true
git checkout -q FETCH_HEAD
git apply "$WHEELS"/patches/*.patch
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMMDEPLOY_BUILD_SDK=OFF -DCMAKE_SKIP_RPATH=ON \
  -DMMDEPLOY_TARGET_DEVICES=cuda -DMMDEPLOY_TARGET_BACKENDS=trt -DTENSORRT_DIR=$sdk -DCUDNN_DIR=$CUDA_HOME \
  -DCUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME \
  -DCMAKE_CUDA_FLAGS="$(for a in 60 70 75 80 86 89; do printf -- '--generate-code=arch=compute_%s,code=sm_%s ' $a $a; done)"
cmake --build build -j "${MAX_JOBS:-$(nproc)}"
mkdir -p mmdeploy/lib mmdeploy/configs
cp "$(find build -name libmmdeploy_tensorrt_ops.so | head -1)" mmdeploy/lib/
cp -r configs/_base_ configs/mmdet mmdeploy/configs/
echo 'recursive-include mmdeploy/configs *.py' >> MANIFEST.in
rm -rf build
grep -q '^name = "onedl-mmdeploy"' pyproject.toml
sed -i 's/^name = "onedl-mmdeploy"/name = "cy-mmdeploy-cu118"/' pyproject.toml
pip wheel . --no-deps --no-build-isolation -w /tmp/raw
repair /tmp/raw/*.whl
