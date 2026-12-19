#!/usr/bin/env bash
# Run from an unpacked, clean copy. Pass optional extract.py flags through to this script.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python extract.py "$@"
python simulate.py
python run.py --workers "${WORKERS:-2}"
python sensitivity.py
python summarize.py
python screening.py
python bridge.py
python diagnostic.py
python -m unittest discover -s tests -v
python verify.py --compare results
python figures.py --source results
