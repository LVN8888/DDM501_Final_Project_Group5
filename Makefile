# Credit Risk API: local workflow.  `make help` lists the targets.
#
# Models are trained and promoted by the retraining pipeline (pipeline/, retrain.yml); git holds
# models/investor/manifest.json, the @champion the API serves.  make pull-model fetches it from R2.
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
.PHONY: help install install-dev lint format test eda openapi pull-model \
        monitoring-check docker-build docker-run ci

# $(info) is printed by make itself, so the spacing is the same in every shell.
I := $(subst x,  ,x)
help:
	$(info Setup)
	$(info $(I)install           API dependencies only: requirements.txt)
	$(info $(I)install-dev       API + ML + lint + EDA dependencies: requirements-dev.txt)
	$(info Checks)
	$(info $(I)lint              ruff check)
	$(info $(I)format            ruff format + ruff check --fix)
	$(info $(I)test              unit tests: API, training, retraining pipeline)
	$(info $(I)monitoring-check  promtool / amtool checks, needs Docker)
	$(info $(I)ci                lint + test + monitoring-check, as in CI)
	$(info $(I)eda               run the EDA notebook and save its outputs)
	$(info $(I)openapi           write the API's OpenAPI specification to docs/openapi.json)
	$(info Model)
	$(info $(I)pull-model        download the @champion of models/investor/manifest.json from R2, verify sha256)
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

# docs/openapi.json is the committed copy of /openapi.json; tests/test_api.py fails when it is stale.
openapi:
	$(PYTHON) -c "import json, pathlib; from app.main import app; pathlib.Path('docs/openapi.json').write_text(json.dumps(app.openapi(), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')"

# Needs requirements-ml.txt and the R2_* variables of .env.example in the environment.
pull-model:
	$(PYTHON) -m pipeline.verify --pull models/investor/investor_credit_risk.joblib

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
