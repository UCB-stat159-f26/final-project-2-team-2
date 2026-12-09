ENV_NAME := berkeley-public-safety
NOTEBOOKS := $(shell git ls-files '*.ipynb' | grep -v '\.ipynb_checkpoints/')

.PHONY: env all

env:
	@if conda env list | grep -q '^$(ENV_NAME) '; then \
		conda env update --name $(ENV_NAME) --file environment.yml --prune; \
	else \
		conda env create --file environment.yml; \
	fi

all:
	@set -e; for notebook in $(NOTEBOOKS); do \
		echo "Executing $$notebook"; \
		conda run -n $(ENV_NAME) jupyter nbconvert \
			--to notebook --execute --inplace \
			--ExecutePreprocessor.timeout=600 "$$notebook"; \
	done
