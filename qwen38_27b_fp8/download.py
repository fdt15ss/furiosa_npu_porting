"""Download one pinned repo. Usage: download.py bf16|fp8 <local_dir>"""
import os
import sys

from huggingface_hub import snapshot_download

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen38_27b import FILES, FP8_REPO, FP8_REV, REPO, REV

which, out = sys.argv[1:3]
repo, rev = (REPO, REV) if which == "bf16" else (FP8_REPO, FP8_REV)
print(snapshot_download(repo, revision=rev, local_dir=out, max_workers=8, allow_patterns=FILES))
