# Local development. Everything here runs on your laptop at no cost.
CLUSTER   ?= f1-telemetry
NAMESPACE ?= telemetry
SESSION   ?= 2024:Monza:R
STRIMZI_VERSION ?= 1.4.0
IMAGE     ?= f1-telemetry:dev
TRAIN_IMAGE ?= f1-telemetry-train:dev
TEST_SEASONS ?= 2021
FEATURES  ?= in_race
# SageMaker runs x86 machines, so the image pushed for it is built for linux/amd64. Its
# tag is the commit, plus the time when the training code has uncommitted changes: the
# repository never moves a tag, so each job names exactly the code it ran.
AWS_REGION ?= us-east-1
TRAIN_TAG := $(shell git rev-parse --short HEAD)$(shell git diff --quiet HEAD -- src pyproject.toml deploy/aws/docker/Dockerfile.train || date +-dirty-%Y%m%d%H%M%S)
VENV      ?= .venv
PY        := $(VENV)/bin/python
DATA_FILE  = data/$(subst :,-,$(SESSION)).parquet

.PHONY: agent-push dev test lint fetch image up replay grafana down pace-data train-image train-docker \
	train-push train-sagemaker

dev:
	python3 -m venv $(VENV)
	$(PY) -m pip install -e ".[dev,source,stream,model,aws]"

test:
	$(PY) -m pytest -q

lint:
	$(VENV)/bin/ruff check . && $(VENV)/bin/ruff format --check .
	helm lint deploy/local/helm/f1-telemetry

fetch:
	$(VENV)/bin/f1t-fetch $(SESSION) $(DATA_FILE)

image:
	docker build -f deploy/local/Dockerfile -t $(IMAGE) .

# Race pace model: build the training table, then train in the same container SageMaker
# would run, with the local folders mounted where SageMaker puts its own.
pace-data:
	$(VENV)/bin/f1t-pace build --curated data/curated --out data/features/pace_laps.parquet

train-image:
	docker build -f deploy/aws/docker/Dockerfile.train -t $(TRAIN_IMAGE) .

train-docker: train-image
	mkdir -p models/pace output/pace
	docker run --rm \
	  -v $(CURDIR)/data/features:/opt/ml/input/data/train:ro \
	  -v $(CURDIR)/models/pace:/opt/ml/model \
	  -v $(CURDIR)/output/pace:/opt/ml/output/data \
	  $(TRAIN_IMAGE) train --test-seasons $(TEST_SEASONS)

# The same image on SageMaker: push it to ECR, then train there. Both use AWS_PROFILE.
# Data prep stays here; f1t-sagemaker uploads only the training table.
train-push:
	acct=$$(aws sts get-caller-identity --query Account --output text) && \
	registry=$$acct.dkr.ecr.$(AWS_REGION).amazonaws.com && \
	aws ecr get-login-password --region $(AWS_REGION) | \
	  docker login --username AWS --password-stdin $$registry && \
	docker buildx build --platform linux/amd64 --provenance=false -f deploy/aws/docker/Dockerfile.train \
	  -t $$registry/f1-telemetry-train:$(TRAIN_TAG) --push . && \
	echo "pushed f1-telemetry-train:$(TRAIN_TAG)"

synth-push:
	acct=$$(aws sts get-caller-identity --query Account --output text) && \
	registry=$$acct.dkr.ecr.$(AWS_REGION).amazonaws.com && \
	aws ecr get-login-password --region $(AWS_REGION) | \
	  docker login --username AWS --password-stdin $$registry && \
	docker buildx build --platform linux/amd64 --provenance=false -f deploy/aws/docker/Dockerfile.synth \
	  -t $$registry/f1-telemetry-train:synth-$(TRAIN_TAG) --push . && \
	echo "pushed f1-telemetry-train:synth-$(TRAIN_TAG)"

# The experiment image with AWS's open-source models (deploy/aws/docker/Dockerfile.automl).
automl-push:
	acct=$$(aws sts get-caller-identity --query Account --output text) && \
	registry=$$acct.dkr.ecr.$(AWS_REGION).amazonaws.com && \
	aws ecr get-login-password --region $(AWS_REGION) | \
	  docker login --username AWS --password-stdin $$registry && \
	docker buildx build --platform linux/amd64 --provenance=false -f deploy/aws/docker/Dockerfile.automl \
	  -t $$registry/f1-telemetry-train:automl-$(TRAIN_TAG) --push . && \
	echo "pushed f1-telemetry-train:automl-$(TRAIN_TAG)"

train-sagemaker:
	$(VENV)/bin/f1t-sagemaker train --image-tag $(TRAIN_TAG) --features $(FEATURES) \
	  --test-seasons $(TEST_SEASONS) --wait

up: image
	mkdir -p data
	kind get clusters | grep -qx $(CLUSTER) || \
	  sed "s|__DATA_DIR__|$(CURDIR)/data|" deploy/local/kind-config.yaml | kind create cluster --config -
	kind load docker-image $(IMAGE) --name $(CLUSTER)
	helm upgrade --install strimzi oci://quay.io/strimzi-helm/strimzi-kafka-operator --version $(STRIMZI_VERSION) \
	  --namespace strimzi --create-namespace --set watchAnyNamespace=true --wait
	helm upgrade --install f1-telemetry deploy/local/helm/f1-telemetry \
	  --namespace $(NAMESPACE) --create-namespace \
	  --set image.repository=$(firstword $(subst :, ,$(IMAGE))) \
	  --set image.tag=$(lastword $(subst :, ,$(IMAGE))) --wait --timeout 10m

# Starts (or restarts) a replay of the cached race. data/ is mounted at /data in the cluster.
replay:
	kubectl -n $(NAMESPACE) delete job replayer --ignore-not-found
	helm upgrade f1-telemetry deploy/local/helm/f1-telemetry -n $(NAMESPACE) --reuse-values \
	  --set replayer.enabled=true --set replayer.sessionFile=/$(DATA_FILE)

grafana:
	@echo "Grafana: http://localhost:3000 (user admin, password from values.yaml)"

down:
	kind delete cluster --name $(CLUSTER)

# The hosted chat agent's image (deploy/aws/terraform/agent.tf): the agent code and the model outputs
# it reads, for Lambda on arm64. Prints the tag to pass as -var agent_image_tag=.
AGENT_TAG := $(shell git rev-parse --short HEAD)-$(shell date +%Y%m%d%H%M%S)
agent-push:
	.venv/bin/python -c "from f1telemetry.app import agent; agent.bundle('build/agent_bundle')" && \
	.venv/bin/python -c "from pathlib import Path; from f1telemetry.cli import dashboard; dashboard.write_data(Path('build/agent_bundle/site_data'))" && \
	acct=$$(aws sts get-caller-identity --query Account --output text) && \
	registry=$$acct.dkr.ecr.$(AWS_REGION).amazonaws.com && \
	aws ecr get-login-password --region $(AWS_REGION) | \
	  docker login --username AWS --password-stdin $$registry && \
	docker buildx build --platform linux/arm64 --provenance=false -f deploy/aws/docker/Dockerfile.agent \
	  -t $$registry/f1-telemetry-agent:$(AGENT_TAG) --push . && \
	echo "pushed f1-telemetry-agent:$(AGENT_TAG)"
