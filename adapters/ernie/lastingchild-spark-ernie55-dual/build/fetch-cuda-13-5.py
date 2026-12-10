import concurrent.futures
import hashlib
import pathlib
import urllib.request

BASE_URL = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/"
out_dir = pathlib.Path("/tmp/cuda-debs")
entries = []
for raw in pathlib.Path("/tmp/cuda-13-5-sbsa.txt").read_text().splitlines():
    line = raw.split("#", 1)[0].strip()
    if not line:
        continue
    _pkg, fname, size_s, hash_s = line.split()
    assert hash_s.startswith("sha256:")
    entries.append((fname, int(size_s), hash_s.split(":", 1)[1]))

def fetch(item):
    fname, expected_size, expected_sha = item
    dst = out_dir / fname
    url = BASE_URL + fname
    for attempt in range(4):
        try:
            urllib.request.urlretrieve(url, dst)
            data = dst.read_bytes()
            if len(data) != expected_size:
                raise ValueError(f"{fname}: size {len(data)} != {expected_size}")
            got = hashlib.sha256(data).hexdigest()
            if got != expected_sha:
                raise ValueError(f"{fname}: sha256 {got} != {expected_sha}")
            return fname
        except Exception:
            if attempt == 3:
                raise

with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
    for done in pool.map(fetch, entries):
        print(f"verified {done}", flush=True)
