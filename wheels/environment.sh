# Shared by the build scripts: the toolchain, the exact torch, and the repair step.
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=$CUDA_HOME/bin:$PATH
/opt/python/cp312-cp312/bin/python -m venv /tmp/venv
source /tmp/venv/bin/activate
pip -q install 'setuptools==80.9.0' wheel ninja numpy cmake==3.31.6 auditwheel patchelf
pip -q install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
mkdir -p /tmp/src && cd /tmp/src
# torch, tensorrt-cu11 and their nvidia-* requirements supply these at run time.
repair() {
  auditwheel repair "$1" -w /out --exclude 'libtorch*' --exclude 'libc10*' --exclude 'libcu*' --exclude 'libnvinfer*'
}
