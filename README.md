# PeakQueue-CiPINN

Code, tests and numerical results for *Estimating Peak Queue Occupancy from Sparse Switch Telemetry Using Standard and Circular Physics-Informed Neural Networks*.

The target is the maximum **recorded dequeue depth** between two retained reports. There is one preceding and one following observation. All learned methods are retrospective. Training a path model requires dense labels. At inference none of the methods receives the interior depth or its maximum.

## What the measurements show

Mean absolute error on 16 held-out switch experiments, in units of 114 buffer cells. Neural scores average five separate fits. The following values use the same held-out runs for each estimator.

| Estimator | 8 records | 16 records | 32 records | 64 records |
| --- | ---: | ---: | ---: | ---: |
| Larger endpoint | 0.3214 | 1.0531 | 2.2019 | 3.3827 |
| Standard PINN | 0.3120 | 0.9728 | 1.7637 | 2.0361 |
| Circular PINN | 0.3123 | 0.9740 | 1.7541 | 2.0440 |
| Gradient boosting | 0.3214 | 1.0531 | 1.6894 | 1.8502 |

The circular representation reduces mean error relative to the standard PINN at spacing 32 only. The paired interval for that comparison includes zero when both seed columns and switch experiments are resampled. Gradient boosting gives the lowest peak MAE at the two widest spacings. The path penalty has a much larger effect on violations of the prescribed increment bound than on the maximum.

## Check the reported results without downloading traces

The experiment was run on Linux with Python 3.12. Use a fresh virtual environment. The first three commands after activation only require NumPy, pandas and Matplotlib. The figures are generated from the reported results. The independent path calculation uses the Python standard library.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 pandas==2.2.3 matplotlib==3.10.8
python verify.py
python figures.py
python bridge.py
~~~

The figures are exported in PNG and PDF formats under `figures/`. Results from the supplied study are kept in `reported/`. New output is written separately in `results/`.

## Reproduce the study from the original data

Use Linux x86-64, a C++20 compiler, the ns-3.44 wheel and CPU PyTorch. Install in the same virtual environment. We use the native headers and shared libraries of the ns-3 wheel. Python bindings for ns-3 are unnecessary.

~~~bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install --no-deps ns3==3.44.post0
bash reproduce.sh
~~~

The default download requests 40 consecutive 8 MiB ranges. The archive host may limit automated downloads. A local copy works with `bash reproduce.sh --archive /path/to/cc_traces.db.tar.gz`. The local input can also be just the first 335,544,320 compressed bytes. The replay checks their SHA-256 digest against `prefix.sha256` before parsing any rows. Reuse existing chunks with `bash reproduce.sh --offline --cache /path/to/chunks` where the directory contains c000 through c039. A clean copy is recommended for a new full run. The default is two parallel model jobs. Use `WORKERS=4 bash reproduce.sh` to change the worker count. The separate sensitivity experiment uses three workers.

The full script extracts data, builds the queue simulation, trains 160 primary networks and 20 sensitivity fits, checks the results, runs the tests and regenerates the figures. The experiment may require several GB of memory. The reference results are retained across reruns. Floating-point computations may differ between CPU libraries. The comparison program reports exact file equality and flags discrepancies outside its specified tolerances. A failed comparison leaves new outputs in place for diagnosis.

For quick checks after installing CPU PyTorch and scikit-learn, run `python -m unittest discover -s tests -v`. Tests requiring the reconstructed traces, simulator output or new tables are skipped until those files exist. To run one fit after preparing the data, use `python run.py --workers 1 --models PINN --gaps 16 --seeds 11 --epochs 1 --out _fits/smoke`. A smoke test cannot reproduce the published tables.

## Data provenance and processing

B. Spang, S. Arslan and N. McKeown, [Updating the theory of buffer sizing](https://doi.org/10.1016/j.peva.2021.102232), Performance Evaluation 151 (2021), 102232. The authors provide the [source code and experiment description](https://github.com/brucespang/ifip21-buffer-sizing) and the [original compressed database](https://drive.google.com/file/d/1HrfHMYLfpcYCgIe9doew8ajCX6GFBJcN/view).

The extraction script parses complete text rows without executing SQL. The prefix contained 12,565,672 port-189 observations across 94 experiment identifiers. We discard four short sequences. After stable sorting by timestamp, the central 65,537 depths are retained from each of 90 independent identifiers. There are 50 training, 16 validation, 16 test and 8 held-out CUBIC experiments. The 24 simulated trials use different units, one 9,000-byte packet per depth unit. The testbed archive, packet records, local model weights and manuscript are excluded from the repository.

Split seed 90421 fixes the partition. For spacing h the training and validation sampling seeds are 50000+h and 50001+h. Fits use 11, 29, 47, 71 and 101. Each training run uses 768 windows per switch experiment and validation uses 256 per experiment. Testing uses all 65,536/h minus two eligible windows per trace. A spacing is a count of records. The actual time between reports can vary.

## Reproduce a particular result

| Quantity | Result files under reported/ | Program |
| --- | --- | --- |
| Missing maxima, endpoint crossings and ambiguity | events.csv, ambiguity.csv | summarize.py, diagnostic.py |
| Interval errors, bias, tails and trajectory fit | scores.csv, per_run.csv, summary.csv | run.py, summarize.py |
| Epoch selection and validation curves | models.csv, validation.csv | run.py, summarize.py |
| Variation across seeds and paired differences | seed_mae.csv, paired.csv, joint.csv | summarize.py, diagnostic.py |
| Radius and residual weight | sensitivity.csv, sensitivity_scores.csv | sensitivity.py |
| Point and validation-offset screening | screen.csv | screening.py |
| Exact return-path probabilities | bridge.csv | bridge.py |
| Figures 1–4 | regenerated from tables or mathematical expressions | figures.py |

Each row of scores.csv gives an evaluation for one experiment, spacing, method and seed. Seed 0 identifies deterministic baselines. For each spacing there are four such baselines and eight neural variants with five fits each. Together the three evaluation cohorts have 48 runs. This gives 8,448 primary evaluations. The four supplementary settings give another 960 evaluations. Per-run summaries average metrics across seeds before resampling the experiments. The paired difference is the first method minus its reference. The bootstrap uses 10,000 draws, with seeds 90100+h for runs alone and 16600+h for runs and seed columns. No adjustment for multiple comparisons is applied.

MLP and CiMLP denote the unpenalized trajectory models. Direct and CiDirect eliminate the free increment analytically. PINN and CiPINN use a learned bounded increment. Circular features are 16 compact Wendland functions of a pair of slopes. LSTM and Transformer estimate scalars. The median and boosting estimators correct the larger endpoint. All scalar peaks are clipped to the endpoint envelope. The path errors and mean positive increment excess are evaluated before projection. A missing path metric means the model has no trajectory. Seed standard deviation is undefined for a single deterministic fit.

Recall for hidden crossings uses intervals where the measured peak reaches 80% of the configured setting but both endpoints remain below it. False positive rate uses all negative intervals. Ratios are stored as fractions. Count columns in screen.csv may be fractional because they are averaged over the fitted networks. These are interval-level decisions, not packet-loss labels.

The article and source packet records are deliberately kept outside this project.
