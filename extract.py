"""Stream an exact 320 MiB prefix of the public IFIP'21 archive.
Read COPY records as text only. No SQL statement is executed.
"""

from pathlib import Path
import numpy as np, gzip, hashlib, urllib.request as http, urllib.parse as up
import argparse, re, time, csv, io
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

FILE_ID = "1HrfHMYLfpcYCgIe9doew8ajCX6GFBJcN"
N = 8 * 1024**2
COUNT = 40
LENGTH = 65537


def download(folder):
    folder.mkdir(exist_ok=True, parents=True)
    if all(
        (folder / f"c{i:03d}").exists() and (folder / f"c{i:03d}").stat().st_size == N
        for i in range(COUNT)
    ):
        return
    page = http.urlopen(
        "https://drive.google.com/uc?export=download&id=" + FILE_ID, timeout=60
    )
    if "html" not in page.headers.get_content_type():
        url = page.geturl()
    else:
        form = page.read(200000).decode()
        action = re.search('action="(https[^"]+)"', form).group(1)
        if up.urlparse(action).hostname != "drive.usercontent.google.com":
            raise ValueError("Unexpected download host")
        url = (
            action
            + "?"
            + up.urlencode(dict(re.findall('name="(.*?)" value="(.*?)"', form)))
        )

    def part(i):
        out = folder / f"c{i:03d}"
        if out.exists() and out.stat().st_size == N:
            return
        for t in range(4):
            try:
                request = http.Request(
                    url, headers={"Range": f"bytes={i*N}-{(i+1)*N-1}"}
                )
                with http.urlopen(request, timeout=90) as r:
                    if r.status != 206 or not r.getheader(
                        "Content-Range", ""
                    ).startswith(f"bytes {i*N}-"):
                        raise ValueError("Server did not honor the range request")
                    data = r.read(N + 1)
                    if len(data) != N:
                        raise IOError("Truncated part")
                    out.write_bytes(data)
                return
            except Exception:
                if t == 3:
                    raise
                time.sleep(2 + t)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(part, range(COUNT)))


def split(meta):
    eligible = meta[meta.n >= LENGTH].copy()
    rng = np.random.default_rng(90421)
    folds = {}
    for (tcp, method, note), group in eligible.groupby(
        ["tcp", "action", "note"], sort=True
    ):
        ids = rng.permutation(sorted(group.id))
        for j, key in enumerate(ids):
            m = max(1, int(np.rint(len(ids) * 0.2)))
            folds[key] = (
                "cubic"
                if tcp == "cubic"
                else "test" if j < m else "validation" if j < 2 * m else "train"
            )
    return folds


def extract(raw, dest):
    dest.mkdir(parents=True, exist_ok=True)
    source = b"".join((raw / f"c{i:03d}").read_bytes() for i in range(COUNT))
    h = hashlib.sha256(source).hexdigest()
    verify = Path(__file__).parent / "prefix.sha256"
    if h != verify.read_text().split()[0]:
        raise ValueError("Archive prefix differs")
    print("Compressed prefix SHA256", h, flush=True)
    metadata = {}
    chunks = defaultdict(list)
    rawfile = gzip.GzipFile(fileobj=io.BytesIO(source))
    stage = 0
    block = []

    def flush():
        if not block:
            return
        df = pd.read_csv(
            io.BytesIO(b"".join(block)),
            sep="\t",
            header=None,
            usecols=[1, 7, 11, 13],
            dtype={1: "int32", 7: "int32", 11: "str", 13: "float64"},
            quoting=csv.QUOTE_NONE,
            float_precision="round_trip",
        )
        for key, g in df.loc[df[1] == 189].groupby(11, sort=False):
            chunks[key].append(g[[13, 7]].to_numpy(copy=True))
        block.clear()

    try:
        for line in rawfile:
            if line.startswith(b"COPY public.experiments "):
                stage = 1
            elif line.startswith(b"COPY public.postcard_traces "):
                stage = 2
            elif line.startswith(b"\\."):
                stage = 0
            elif stage == 1:
                x = line.decode().split("\t")
                metadata[x[4]] = [x[2], x[1], int(x[6]), int(x[9]), x[11]]
            elif stage == 2 and line.endswith(b"\n"):
                block.append(line)
                if len(block) >= 100000:
                    flush()
    except EOFError:
        pass  # expected, only the checksummed prefix was requested
    flush()
    rows = []
    arrays = {}
    for k in sorted(chunks):
        t, q = np.vstack(chunks[k]).T
        rows.append(
            [
                k,
                *metadata[k],
                len(t),
                int((np.diff(t) < 0).sum()),
                int((np.diff(t) == 0).sum()),
            ]
        )
        if len(t) < LENGTH:
            continue
        start = (len(q) - LENGTH) // 2
        ix = np.argsort(t, kind="stable")[start : start + LENGTH]
        assert q.min() >= 0 and q.max() <= 65535
        arrays[k] = q[ix].astype("<u2")
    df = pd.DataFrame(
        rows,
        columns="id tcp action setting_cells flows note n backsteps equal_times".split(),
    )
    df["split"] = df.id.map(split(df)).fillna("excluded")
    df["crop_start"] = np.where(df.n >= LENGTH, (df.n - LENGTH) // 2, -1)
    df["crop_sha256"] = [
        hashlib.sha256(arrays[key].tobytes()).hexdigest() if key in arrays else ""
        for key in df.id
    ]
    df.to_csv(dest / "runs.csv", index=False)
    np.savez_compressed(dest / "depths.npz", **arrays)
    print(
        df.groupby(["tcp", "split"]).size().unstack(fill_value=0),
        df.split.value_counts(),
        df.n.sum(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("_raw"))
    p.add_argument("--output", type=Path, default=Path("data"))
    p.add_argument("--offline", action="store_true")
    p.add_argument(
        "--archive",
        type=Path,
        help="Read a local compressed archive or its exact 320 MiB prefix",
    )
    a = p.parse_args()
    if a.archive:
        a.cache.mkdir(parents=True, exist_ok=True)
        with a.archive.open("rb") as archive:
            for i in range(COUNT):
                b = archive.read(N)
                if len(b) != N:
                    raise ValueError("Archive is shorter than the 320 MiB prefix")
                target = a.cache / f"c{i:03d}"
                if target.exists() and target.read_bytes() != b:
                    raise ValueError(
                        "Cache contains a different prefix. Select a fresh --cache directory."
                    )
                if not target.exists():
                    target.write_bytes(b)
    elif not a.offline:
        download(a.cache)
    extract(a.cache, a.output)
