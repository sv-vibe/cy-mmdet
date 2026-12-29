#!/usr/bin/env bash
# Build the cy-mmdet-trt wheel with the MMDeploy TensorRT plugin. Run inside
# pytorch/manylinux2_28-builder:cuda11.8 with the repository at /repository, writing to /out.
set -euo pipefail
COMMIT=02fe69824b33b1321d8abe07a0ce854fd84fbdbd
TENSORRT=10.13.0
CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES:-60 70 75 80 86 89}
export CUDA_HOME=/usr/local/cuda-${CUDA:-11.8}
export PATH=$CUDA_HOME/bin:$PATH
/opt/python/cp312-cp312/bin/python -m venv /tmp/venv
source /tmp/venv/bin/activate
pip -q install 'setuptools==80.9.0' wheel ninja cmake==3.31.6
mkdir -p /tmp/src && cd /tmp/src

# Fetch one commit or tag, repeating after a broken connection.
fetch() {
  git init -q "$1"
  git -C "$1" remote add origin "$2"
  for attempt in 1 2 3 4; do
    if git -C "$1" fetch -q --depth 1 --filter=blob:none origin "$3"; then return; fi
    sleep $((attempt * 5))
  done
  return 1
}

if [ ! -f "${TENSORRT_WHEEL:=/tmp/src/tensorrt.whl}" ]; then
  curl -fsSL --retry 4 -o "$TENSORRT_WHEEL" "https://pypi.nvidia.com/tensorrt-cu11-libs/tensorrt_cu11_libs-$TENSORRT.35-py2.py3-none-manylinux_2_28_x86_64.whl"
fi
sdk=/tmp/src/tensorrt; mkdir -p $sdk/lib
fetch headers https://github.com/NVIDIA/TensorRT refs/tags/v$TENSORRT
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
git checkout -q FETCH_HEAD
git apply /repository/packaging/patches/*.patch
flags=""
for architecture in $CUDA_ARCHITECTURES; do
  flags+=" --generate-code=arch=compute_$architecture,code=sm_$architecture"
done
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMMDEPLOY_BUILD_SDK=OFF -DCMAKE_SKIP_RPATH=ON \
  -DMMDEPLOY_TARGET_DEVICES=cuda -DMMDEPLOY_TARGET_BACKENDS=trt -DTENSORRT_DIR=$sdk -DCUDNN_DIR="$CUDA_HOME" \
  -DCUDA_TOOLKIT_ROOT_DIR="$CUDA_HOME" -DCMAKE_CUDA_FLAGS="$flags"
cmake --build build -j "${MAX_JOBS:-$(nproc)}"

cp -r /repository/inference /tmp/src/package && cd /tmp/src/package
plugin=src/cy_mmdet_trt/libmmdeploy_tensorrt_ops.so
cp "$(find ../mmdeploy/build -name libmmdeploy_tensorrt_ops.so | head -1)" $plugin
strip --strip-unneeded $plugin
# A search path left over from the build directory would load libraries from /tmp.
if readelf -d $plugin | grep -E 'R(UN)?PATH'; then echo "The plugin contains a search path" >&2; exit 1; fi
pip wheel . --no-deps --no-build-isolation -w /tmp/raw
wheel tags --remove --platform-tag manylinux_2_28_x86_64 /tmp/raw/*.whl
cp /tmp/raw/*.whl /out/
