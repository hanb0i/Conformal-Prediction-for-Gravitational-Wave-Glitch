"""
Fetch the Gravity Spy releases from Zenodo with checksum verification.

Zenodo record 5649212 -- Glanzer et al. (2023) ML classifications, 8 CSVs.
Zenodo record 13904422 -- Crowston (2024) individual volunteer classifications.

Downloads are retried and verified against the MD5 in the Zenodo API. A
truncated file is a silent poison in this pipeline, so nothing is accepted
without a checksum match.

Usage:  python fetch_data.py [--record 5649212] [--dest data/ml]

Selected files only (added for the training-overlap check, training_overlap.py):
a record can mix small metadata files with multi-GB image archives, so
`--only` restricts the download to named file keys and `--max-bytes` refuses
any selected file above a size cap. `--list` prints the record's files and
checksums without downloading anything. With none of these flags the
behaviour is unchanged: every file in the record is fetched.

    python fetch_data.py --record 1476551 --dest data/training \
        --only trainingset_v1d1_metadata.csv --max-bytes 50000000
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
    # The last attempt's download has not been verified yet; check it.
    if os.path.exists(dest) and os.path.getsize(dest) == size and md5(dest) == want:
        print(f"  {os.path.basename(dest):32s} OK ({size:,} bytes)")
        return True
    print(f"  GIVING UP on {os.path.basename(dest)}")
    return False


def main():
    ap = argparse.ArgumentParser(
        description="Fetch a Zenodo record's files with MD5 verification.")
    ap.add_argument("--record", default="5649212")
    ap.add_argument("--dest", default="data/ml")
    ap.add_argument("--only", default="",
                    help="comma-separated file keys to fetch; default all. A "
                         "key not present in the record is an error.")
    ap.add_argument("--max-bytes", type=int, default=0,
                    help="refuse (and stop on) any selected file larger than "
                         "this many bytes; 0 = no cap")
    ap.add_argument("--list", action="store_true",
                    help="list the record's files, sizes and checksums, and "
                         "download nothing")
    args = ap.parse_args()

    rec = json.loads(curl(API.format(args.record)))

    print(f"record {rec['id']}  doi {rec['doi']}")
    print(f"title  {rec['metadata']['title']}")

    files = rec["files"]
    if args.list:
        for f in files:
            print(f"  {f['key']:40s} {f['size']:>15,}  {f['checksum']}")
        return
    if args.only:
        want_keys = [k.strip() for k in args.only.split(",") if k.strip()]
        have = {f["key"] for f in files}
        missing = [k for k in want_keys if k not in have]
        if missing:
            sys.exit(f"--only names files not in record {rec['id']}: "
                     f"{missing}. Available: {sorted(have)}. Stopping.")
        files = [f for f in files if f["key"] in want_keys]
        print(f"--only: {len(files)} of {len(rec['files'])} files selected")
    if args.max_bytes:
        big = [f for f in files if f["size"] > args.max_bytes]
        if big:
            sys.exit("--max-bytes: refusing files larger than "
                     f"{args.max_bytes:,} bytes: "
                     + ", ".join(f"{f['key']} ({f['size']:,})" for f in big))
    os.makedirs(args.dest, exist_ok=True)

    ok = True
    for f in files:
        want = f["checksum"].split(":", 1)[-1]
        ok &= fetch(f["links"]["self"], os.path.join(args.dest, f["key"]),
                    f["size"], want)
    if not ok:
        sys.exit("One or more files failed verification.")
    print("all files verified")


if __name__ == "__main__":
    main()
