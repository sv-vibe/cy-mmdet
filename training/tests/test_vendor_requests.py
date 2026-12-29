"""Importing the training stack contacts nobody."""

import json
import os
import subprocess
import sys

PROGRAM = """
import json, sys
hosts = []
def block(event, args):
    if event == "socket.getaddrinfo":
        hosts.append(str(args[0]))
        raise OSError("tests must not reach the network")
sys.addaudithook(block)
from cy_mmdet.cli import _disable_vendor_requests
_disable_vendor_requests()
import mmdet.apis, mmdet.datasets, mmcv.ops, mmdeploy.apis
print(json.dumps([hosts, sys.modules["onedl"] is None]))
"""


def test_imports_make_no_requests() -> None:
    environment = {key: value for key, value in os.environ.items() if key != "NO_ALBUMENTATIONS_UPDATE"}
    result = subprocess.run(
        [sys.executable, "-c", PROGRAM], env=environment, capture_output=True, text=True, check=True
    )
    assert json.loads(result.stdout.splitlines()[-1]) == [[], True]
