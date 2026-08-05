"""
Fetch the Gravity Spy releases from Zenodo with checksum verification.

Zenodo record 5649212 -- Glanzer et al. (2023) ML classifications, 8 CSVs.
Zenodo record 13904422 -- Crowston (2024) individual volunteer classifications.

Downloads are retried and verified against the MD5 in the Zenodo API. A
truncated file is a silent poison in this pipeline, so nothing is accepted
without a checksum match.

Usage:  python fetch_data.py [--record 5649212] [--dest data/ml]
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys

API = "https://zenodo.org/api/records/{}"


def curl(url, dest=None):
    """Transport via curl -- the system python here has no usable CA bundle."""
    cmd = ["curl", "-sSL", "--fail", "--retry", "3", "--retry-delay", "2", url]
    if dest:
        cmd += ["-o", dest]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode()[:300] or f"curl exit {r.returncode}")
    return r.stdout


def md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dest, size, want, tries=4):
    for attempt in range(1, tries + 1):
        if os.path.exists(dest) and os.path.getsize(dest) == size:
            got = md5(dest)
            if got == want:
                print(f"  {os.path.basename(dest):32s} OK ({size:,} bytes)")
                return True
            print(f"  checksum mismatch ({got} != {want}), refetching")
        print(f"  downloading {os.path.basename(dest)} attempt {attempt}...")
        try:
            curl(url, dest)
        except Exception as e:  # noqa: BLE001 - report and retry, never continue silently
            print(f"  transfer failed: {e}")
    print(f"  GIVING UP on {os.path.basename(dest)}")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default="5649212")
    ap.add_argument("--dest", default="data/ml")
    args = ap.parse_args()

    rec = json.loads(curl(API.format(args.record)))

    print(f"record {rec['id']}  doi {rec['doi']}")
    print(f"title  {rec['metadata']['title']}")
    os.makedirs(args.dest, exist_ok=True)

    ok = True
    for f in rec["files"]:
        want = f["checksum"].split(":", 1)[-1]
        ok &= fetch(f["links"]["self"], os.path.join(args.dest, f["key"]),
                    f["size"], want)
    if not ok:
        sys.exit("One or more files failed verification.")
    print("all files verified")


if __name__ == "__main__":
    main()
