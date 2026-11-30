"""SHA256 of every safetensors shard of both checkpoints against the Hugging Face LFS hashes (or a saved manifest).

Usage: verify_shards.py <raw_dir> <fp8_official_dir> <out.json> [ref.json]
out.json / ref.json: {"bf16": {file: sha256}, "fp8": {file: sha256}}. When ref.json is missing, out.json is
also copied there so later runs check against the frozen manifest.
"""
import hashlib, json, os, shutil, sys, urllib.request
from concurrent.futures import ProcessPoolExecutor as E

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen38_27b import FP8_REPO, FP8_REV, REPO, REV


def h(args):
    d, n = args
    x = hashlib.sha256()
    with open(os.path.join(d, n), "rb") as f:
        while b := f.read(1 << 24):
            x.update(b)
    return n, x.hexdigest()


def remote(repo, rev):
    m = json.load(urllib.request.urlopen(urllib.request.Request(
        f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true", headers={"User-Agent": "hf-check"}), timeout=60))
    return {s["rfilename"]: s["lfs"]["sha256"] for s in m["siblings"] if s.get("lfs") and s["rfilename"].endswith(".safetensors")}


def main():
    raw, fp8, out_json = sys.argv[1:4]
    ref_json = sys.argv[4] if len(sys.argv) > 4 else ""
    if ref_json and os.path.isfile(ref_json):
        exp = json.load(open(ref_json)); src = ref_json
    else:
        exp = {"bf16": remote(REPO, REV), "fp8": remote(FP8_REPO, FP8_REV)}; src = "huggingface api"
    res, bad = {}, []
    with E(6) as e:
        for key, d in (("bf16", raw), ("fp8", fp8)):
            res[key] = dict(e.map(h, [(d, n) for n in exp[key]]))
            bad += [f"{key}/{n}" for n in exp[key] if res[key][n] != exp[key][n]]
    print("reference", src, "checked", sum(len(v) for v in exp.values()), "bad", bad, flush=True)
    json.dump(res, open(out_json, "w"), indent=1)
    if not bad and ref_json and not os.path.isfile(ref_json):
        shutil.copy(out_json, ref_json); print("saved manifest", ref_json)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
