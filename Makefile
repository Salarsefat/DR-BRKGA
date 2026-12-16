PY ?= python3
TRACE = data/NASA-iPSC-1993-3.1-cln.swf.gz
EXPERIMENTS = main_T1 main_T2 main_T3 main_T4 seq_control ablation budget_5x \
              w_makespan w_response w_reliability

.PHONY: all test instances experiments stats dev phase2 faults dominance cloudsim check
.NOTPARALLEL:

all: test experiments stats dominance faults phase2

test:
	$(PY) scripts/verify_freeze.py
	$(PY) -m pytest -q

instances:
	$(PY) scripts/download_trace.py
	$(PY) scripts/make_instances.py --trace $(TRACE)

experiments: instances
	for e in $(EXPERIMENTS); do $(PY) scripts/run_test.py $$e || exit 1; done

stats:
	$(PY) scripts/analyze_test.py

dev: instances
	$(PY) scripts/run_development.py
	$(PY) scripts/tune_dev.py --methods GA PSO ABC GWO GWO-REF RKGA RKPSO ILS
	$(PY) scripts/select_configs.py

phase2: instances
	$(PY) scripts/phase2_dev.py

faults:
	$(PY) scripts/fault_injection.py

dominance:
	$(PY) scripts/dominance_feasibility.py

cloudsim:
	cd cloudsim-validation && mvn -q package
	$(PY) scripts/validate_cloudsim.py

check:
	$(PY) scripts/rerun_stage.py results/test/main_T1 --sample 50 --check --atol 1e-12
