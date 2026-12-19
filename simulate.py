"""Build the supplemental ns-3 queue experiment with the Linux wheel."""

import subprocess, sys, pathlib, argparse, tempfile
import numpy as np, pandas as pd
from importlib.util import find_spec


def main(out):
    libroot = pathlib.Path(next(iter(find_spec("ns3").submodule_search_locations)))
    lib = libroot / "lib64"
    with tempfile.TemporaryDirectory() as d:
        binary = pathlib.Path(d) / "trial"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++20",
                str(pathlib.Path(__file__).with_name("simulate.cc")),
                f"-I{libroot}/include",
                f"-L{lib}",
                f"-Wl,-rpath,{lib}",
                "-lns3.44-network",
                "-lns3.44-core",
                "-o",
                binary,
            ],
            check=True,
        )
        with open(pathlib.Path(d) / "rows.csv", "wb") as f:
            subprocess.run([binary], stdout=f, check=True)
        x = pd.read_csv(pathlib.Path(d) / "rows.csv")
    q = x.depth.to_numpy().reshape(24, 65537).astype("int32")
    assert np.abs(np.diff(q, axis=1)).max() <= 1
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "ns3.npz", depth=q.astype("uint8"))
    print(q.shape, q.mean(axis=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=pathlib.Path, default=pathlib.Path("data"))
    main(p.parse_args().output)
