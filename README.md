# Reliability-aware cloud load balancing · DR framework v2

This repository contains the experiment code for *Reliability-aware load balancing in cloud computing with a QoS-driven random-key decoder: a reproducible performance evaluation*.

DR-PSO, DR-BRKGA and DR-GWO use the same decoder to turn random keys into task assignments on heterogeneous virtual machines. The decoder accounts for reliability and load. Each machine executes its shortest tasks first. DR-PSO was selected on development data as the primary method for version 2.

The test suite covers 151 instances across five workload sets, including a NASA trace and a 100-VM scenario. The main comparisons use a budget of 1,010 evaluations and 30 runs per stochastic method and instance. The [original DR-BRKGA implementation](https://github.com/Salarsefat/DR-BRKGA/tree/7a5de56800b7216e914a51adc53b8ca63a567200) remains available.

## Install and verify

Use Linux with Python 3.13, Make and a C11 compiler. The native evaluator builds on first use. Set `CC=clang` to use Clang. The CloudSim Plus replay also requires JDK 21 and Maven.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python scripts/freeze_v2.py --check
make test
```

## Run the experiments

Run `make all` for the full experiment pipeline. It downloads and verifies the NASA workload, regenerates the development and legacy inputs, repeats design stages E1–E6 and runs the test suite with the published settings. It then generates certificates, validation results, timings, statistics and figures. Use an otherwise idle machine for timing.

For a smaller run, start with the first workload set.

```sh
make trace
python scripts/make_instances.py --trace data/NASA-iPSC-1993-3.1-cln.swf.gz --only test
python scripts/run_test.py main_T1
make check
```

`make check` verifies the frozen files and replays 50 runs from the local T1 output. Numerical results can vary across platforms. The freeze record uses Unix paths and line endings.

## Inspect the study

- [Frozen configuration](configs/algorithms_v2.yaml) and [checksums](experiments/FREEZE_v2.json) specify the tested implementation. The original freeze commit refers to the research workspace.
- [Test experiments](configs/experiments_v2.yaml) and [post hoc analysis](configs/experiments_posthoc.yaml) are separate. GWO-REF runs in the frozen campaign but is excluded from reported comparisons by [the reporting configuration](configs/report_v2.yaml).
- [Lower bounds](src/ralb/bounds.py) provide certificates for the fitness gaps.
- Generated runs go to `results/test/`, summary tables to `results/stats/` and plots to `paper/figures/`. The manuscript and generated outputs are outside this code release.
