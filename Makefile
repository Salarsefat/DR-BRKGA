# Version 2 experiments using the published configuration
.NOTPARALLEL:
PY ?= python3
TRACE = data/NASA-iPSC-1993-3.1-cln.swf.gz

.PHONY: freeze all test trace instances design testphase posthoc certificates validation \
        feasibility timing stats figures check

all: test instances design testphase posthoc certificates validation feasibility \
     timing stats figures

test:
	$(PY) -m pytest -q

$(TRACE):
	$(PY) scripts/download_trace.py

trace: $(TRACE)

# Generate development inputs, including the legacy validation suite.
instances: $(TRACE)
	$(PY) scripts/make_instances.py --trace $(TRACE) --only dev
	$(PY) scripts/make_instances.py --trace $(TRACE) --suite legacy_test --only test --out legacy_v1/results/instances

# design stages on development data (about 25 min on two cores)
design:
	for s in E1 E2 E3 E4 E5 E6; do $(PY) scripts/dev_v2.py $$s || exit 1; done

# writes configs/algorithms_v2.yaml and experiments/FREEZE_v2.json (refuses to overwrite)
freeze:
	$(PY) scripts/freeze_v2.py

# test instances, all frozen experiments and the rolling-horizon experiment (about 2 h)
testphase: $(TRACE)
	$(PY) scripts/freeze_v2.py --check
	$(PY) scripts/make_instances.py --trace $(TRACE) --only test
	$(PY) scripts/run_test.py all
	$(PY) scripts/run_online.py

# experiments added after the test results were known (marked post hoc in the manuscript)
posthoc:
	$(PY) scripts/run_test.py --config configs/experiments_posthoc.yaml --out results/posthoc ablation_w_fe

certificates:
	$(PY) scripts/certify_v2.py

validation:
	$(PY) scripts/fault_injection_v2.py
	cd cloudsim-validation && mvn -q package
	$(PY) scripts/validate_cloudsim.py

feasibility:
	$(PY) scripts/feasibility_v2.py

# run on an otherwise idle machine
timing:
	$(PY) scripts/timing_v2.py

stats:
	$(PY) scripts/design_values.py
	$(PY) scripts/analyze_v2.py

figures:
	$(PY) scripts/make_figures_v2.py

check:
	$(PY) scripts/freeze_v2.py --check
	$(PY) scripts/rerun_stage.py results/test/main_T1 --sample 50 --check
