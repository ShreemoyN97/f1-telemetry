# Local development. Everything here runs on your laptop at no cost.
CLUSTER   ?= f1-telemetry
NAMESPACE ?= telemetry
SESSION   ?= 2024:Monza:R
STRIMZI_VERSION ?= 1.4.0
IMAGE     ?= f1-telemetry:dev
TRAIN_IMAGE ?= f1-telemetry-train:dev
TEST_SEASONS ?= 2021
VENV      ?= .venv
PY        := $(VENV)/bin/python
DATA_FILE  = data/$(subst :,-,$(SESSION)).parquet

.PHONY: dev test lint fetch image up replay grafana down pace-data train-image train-docker

dev:
	python3 -m venv $(VENV)
	$(PY) -m pip install -e ".[dev,source,stream,model]"

test:
	$(PY) -m pytest -q

lint:
	$(VENV)/bin/ruff check . && $(VENV)/bin/ruff format --check .
	helm lint helm/f1-telemetry

fetch:
	$(VENV)/bin/f1t-fetch $(SESSION) $(DATA_FILE)

image:
	docker build -t $(IMAGE) .

# Race pace model: build the training table, then train in the same container SageMaker
# would run, with the local folders mounted where SageMaker puts its own.
pace-data:
	$(VENV)/bin/f1t-pace build --curated data/curated --out data/features/pace_laps.parquet

train-image:
	docker build -f Dockerfile.train -t $(TRAIN_IMAGE) .

train-docker: train-image
	mkdir -p models/pace output/pace
	docker run --rm \
	  -v $(CURDIR)/data/features:/opt/ml/input/data/train:ro \
	  -v $(CURDIR)/models/pace:/opt/ml/model \
	  -v $(CURDIR)/output/pace:/opt/ml/output/data \
	  $(TRAIN_IMAGE) train --test-seasons $(TEST_SEASONS)

up: image
	mkdir -p data
	kind get clusters | grep -qx $(CLUSTER) || \
	  sed "s|__DATA_DIR__|$(CURDIR)/data|" kind-config.yaml | kind create cluster --config -
	kind load docker-image $(IMAGE) --name $(CLUSTER)
	helm upgrade --install strimzi oci://quay.io/strimzi-helm/strimzi-kafka-operator --version $(STRIMZI_VERSION) \
	  --namespace strimzi --create-namespace --set watchAnyNamespace=true --wait
	helm upgrade --install f1-telemetry helm/f1-telemetry \
	  --namespace $(NAMESPACE) --create-namespace \
	  --set image.repository=$(firstword $(subst :, ,$(IMAGE))) \
	  --set image.tag=$(lastword $(subst :, ,$(IMAGE))) --wait --timeout 10m

# Starts (or restarts) a replay of the cached race. data/ is mounted at /data in the cluster.
replay:
	kubectl -n $(NAMESPACE) delete job replayer --ignore-not-found
	helm upgrade f1-telemetry helm/f1-telemetry -n $(NAMESPACE) --reuse-values \
	  --set replayer.enabled=true --set replayer.sessionFile=/$(DATA_FILE)

grafana:
	@echo "Grafana: http://localhost:3000 (user admin, password from values.yaml)"

down:
	kind delete cluster --name $(CLUSTER)
