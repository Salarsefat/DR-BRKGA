# DR-BRKGA for reliability-aware cloud load balancing

DR-BRKGA uses a biased random-key genetic algorithm to schedule independent tasks on heterogeneous virtual machines. A QoS-driven decoder assigns tasks, orders them by shortest processing time and refines bottleneck assignments.

This repository accompanies *Reliability-aware load balancing in cloud computing with a QoS-driven random-key decoder: a reproducible performance evaluation*. Maintained by Salar Sefati.

## Run the experiments

Use a Unix-like environment with Python 3.13, Make and a C11 compiler. The native evaluator builds automatically. Set `CC=clang` if GCC is unavailable.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make test
make all
```

`make test` checks the frozen code and configuration hashes and runs the unit tests offline. For a smaller first run after setup, replace `make all` with the following commands.

```sh
make instances
python scripts/run_test.py main_T1
make check
```

The first instance build downloads the NASA iPSC/860 workload from the CloudSim Plus examples and verifies its SHA-256 checksum. The generator creates 10 development and 145 test instances. The four test sets cover uniform, log-normal, trace-based and 40-VM workloads.

## Inspect the results

`make all` uses the frozen settings in `configs/algorithms_final.yaml`. It runs all ten test experiments, statistical analysis, dominance checks, fault injection and the second-phase development study. The main comparisons use 1,010 evaluations and 30 runs per stochastic method and instance.

- Inspect individual seeds, schedules and metrics under `results/test/<experiment>/`.
- Compare methods in `results/stats/summary_T1.csv` through `summary_T4.csv`. The matching ranks, paired tests and improvement files use instance-level comparisons.
- Run `make stats` to recompute statistics from all ten completed experiments.
- Run `make dev` to regenerate tuning stages D2–D5 and compare the selected settings with the frozen ones. This is independent of the main test runs.
- Run `make cloudsim` after T1 for the optional CloudSim Plus replay with JDK 21 and Maven 3.9.

The Python and C implementations live in `src/ralb/`. DR-BRKGA is registered as `RKGA` in the experiment configuration. GWO-REF is a reconstruction from the published description. Generated files stay in the ignored `data/` and `results/` directories.

## Numerical reproducibility

The reference environment used Ubuntu 24.04 on x86-64, GCC 13.3 and Python 3.13.18 with the package versions in `requirements.txt`. Floating-point differences can change search decisions across platforms. `make check` replays 50 local T1 runs with an absolute fitness tolerance of 1e-12. For exact comparison, run `python scripts/rerun_stage.py results/test/main_T1 --sample 50 --check`.
