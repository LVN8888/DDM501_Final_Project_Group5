# Credit Risk API: local workflow.  `make help` lists the targets.
#
# Model release flow:  make train  ->  make push-model  ->  commit + push models/manifest.json
#                      -> CI pulls that exact model from R2 and evaluates it (make ci-model).
#
# Recipes only call python and docker, so they run the same from PowerShell, cmd or Git Bash.
# Use another interpreter with:  make test PYTHON=.venv/Scripts/python

PYTHON ?= python
IMAGE ?= credit-api
EDA_NB := eda/eda_german_credit.ipynb
PROMETHEUS_IMAGE := quay.io/prometheus/prometheus:v3.5.5
ALERTMANAGER_IMAGE := quay.io/prometheus/alertmanager:v0.35.1
MONITORING_MOUNT := --mount type=bind,source=$(CURDIR)/monitoring,target=/config,readonly --workdir /config

.DEFAULT_GOAL := help
.PHONY: help install install-dev lint format test eda train push-model release-model pull-model \
        check-model evaluate ci-model monitoring-check docker-build docker-run ci

# $(info) is printed by make itself, so the spacing is the same in every shell.
I := $(subst x,  ,x)
help:
	$(info Setup)
	$(info $(I)install           API dependencies only: requirements.txt)
	$(info $(I)install-dev       API + ML + lint + EDA dependencies: requirements-dev.txt)
	$(info Checks)
	$(info $(I)lint              ruff check)
	$(info $(I)format            ruff format + ruff check --fix)
	$(info $(I)test              unit tests: API, model registry, training pipeline)
	$(info $(I)monitoring-check  promtool / amtool checks, needs Docker)
	$(info $(I)ci                lint + test + monitoring-check, as in CI)
	$(info $(I)eda               run the EDA notebook and save its outputs)
	$(info Model release: train locally, store in R2, CI evaluates)
	$(info $(I)train             check the training code is committed, then python -m ml.train)
	$(info $(I)push-model        upload models/ to R2 as a new version, write models/manifest.json)
	$(info $(I)release-model     train + push-model)
	$(info $(I)check-model       registered model still matches the code and library versions)
	$(info $(I)pull-model        download the registered model from R2, verify sha256)
	$(info $(I)evaluate          python -m ml.evaluate on the model in models/)
	$(info $(I)ci-model          check-model + pull-model + evaluate, as in CI)
	$(info Container)
	$(info $(I)docker-build      build the API image)
	$(info $(I)docker-run        run it on 127.0.0.1:8000 with the mock model)
	@cd .

install:
	$(PYTHON) -m pip install -r requirements.txt

install-dev:
	$(PYTHON) -m pip install -r requirements-dev.txt

lint:
	$(PYTHON) -m ruff check .

format:
	$(PYTHON) -m ruff format .
	$(PYTHON) -m ruff check --fix .

test:
	$(PYTHON) -m unittest discover -s tests -v

# UTF-8 mode: on Windows, jupyter otherwise reads the notebook (Vietnamese text) as cp1252.
eda: export PYTHONUTF8 = 1
eda:
ifeq ($(wildcard $(EDA_NB)),)
	@echo No EDA notebook at $(EDA_NB) on this branch.
else
	$(PYTHON) -m jupyter execute --inplace --timeout=600 $(EDA_NB)
endif

train:
	$(PYTHON) -m ml.registry preflight
	$(PYTHON) -m ml.train

push-model:
	$(PYTHON) -m ml.registry push

release-model:
	$(MAKE) train
	$(MAKE) push-model

check-model:
	$(PYTHON) -m ml.registry check

pull-model:
	$(PYTHON) -m ml.registry pull

evaluate:
	$(PYTHON) -m ml.evaluate

ci-model:
	$(MAKE) check-model
	$(MAKE) pull-model
	$(MAKE) evaluate

monitoring-check:
	docker run --rm --entrypoint /bin/promtool $(MONITORING_MOUNT) $(PROMETHEUS_IMAGE) check config prometheus.yml
	docker run --rm --entrypoint /bin/promtool $(MONITORING_MOUNT) $(PROMETHEUS_IMAGE) test rules alert_rules.test.yml
	docker run --rm --entrypoint /bin/amtool $(MONITORING_MOUNT) $(ALERTMANAGER_IMAGE) check-config alertmanager.yml

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p 127.0.0.1:8000:8000 -e MOCK_MODEL=true $(IMAGE)

ci:
	$(MAKE) lint
	$(MAKE) test
	$(MAKE) monitoring-check
