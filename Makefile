PYTHON ?= python3
PYTHONPATH := $(CURDIR)/src
export PYTHONPATH
ARTIFACTS ?= artifacts
ARCH ?=

.PHONY: all test lint env list verify run-specs fetch-samples build clean

all: test

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	ruff check src tests

env:
	$(PYTHON) -m rocm10_samples_compat check-env --strict

list:
	$(PYTHON) -m rocm10_samples_compat list-batches

verify:
	$(PYTHON) -m rocm10_samples_compat verify-checkout

# Run every sample that has a spec (target environment only).
run-specs:
	@status=0; for s in $$($(PYTHON) -m rocm10_samples_compat list-specs); do \
		$(PYTHON) -m rocm10_samples_compat run-sample --sample $$s \
			--artifacts $(ARTIFACTS) $(if $(ARCH),--arch $(ARCH),) || status=1; \
	done; exit $$status

fetch-samples:
	./scripts/fetch_cuda_samples.sh

build:
	$(PYTHON) -m build

clean:
	rm -rf build dist .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name '*.egg-info' -prune -exec rm -rf {} +
