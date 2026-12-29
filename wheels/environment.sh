# Shared by the build scripts: the toolchain, the exact torch, and the repair step.
export CUDA_HOME=/usr/local/cuda-11.8
export PATH=$CUDA_HOME/bin:$PATH
/opt/python/cp312-cp312/bin/python -m venv /tmp/venv
source /tmp/venv/bin/activate
pip -q install 'setuptools==80.9.0' wheel ninja numpy cmake==3.31.6 auditwheel patchelf
pip -q install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
WHEELS=$(cd "$(dirname "$0")" && pwd)
mkdir -p /tmp/src && cd /tmp/src
# Fetch one commit or tag, repeating after a broken connection.
fetch() {
  git init -q "$1"
  for attempt in 1 2 3 4; do
    if git -C "$1" fetch -q --depth 1 --filter=blob:none "$2" "$3"; then return; fi
    sleep $((attempt * 5))
  done
  return 1
}
# torch, tensorrt-cu11 and their nvidia-* requirements supply these at run time.
repair() {
  # A search path left over from the build directory would load libraries from /tmp.
  rm -rf /tmp/check && python -m zipfile -e "$1" /tmp/check
  if find /tmp/check -name '*.so' -exec readelf -d {} + | grep -E 'R(UN)?PATH.*/(tmp|usr)'; then
    echo "The wheel contains a build path" >&2
    return 1
  fi
  auditwheel repair "$1" -w /out --exclude 'libtorch*' --exclude 'libc10*' --exclude 'libcu*' --exclude 'libnvinfer*'
}
