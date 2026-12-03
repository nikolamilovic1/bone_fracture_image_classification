# ==== Config ====
IMAGE ?= fracture-xray:dev
DOCKER ?= docker
DATA_DIR ?= ./data/Bone_Fracture_Binary_Classification/Bone_Fracture_Binary_Classification
PORT ?= 7860
# Extra CLI overrides for train, e.g.:
# make train ARGS="model.name=efficientnet_b0 train.max_epochs=5"
ARGS ?=

# Load .env if present (for WANDB_API_KEY)
-include .env
export $(shell [ -f .env ] && sed 's/=.*//' .env)

# Common docker run args
RUN_BASE = --gpus all --rm -v $(PWD):/workspace --shm-size=2g

# Pass W&B key only if defined
ifdef WANDB_API_KEY
  WANDB_FLAG = -e WANDB_API_KEY=$(WANDB_API_KEY)
else
  WANDB_FLAG =
endif

.PHONY: build shell train train-fake evaluate evaluate-fake demo

# ==== Targets ====

build:
	$(DOCKER) build -f docker/Dockerfile -t $(IMAGE) .

shell:
	$(DOCKER) run -it $(RUN_BASE) $(WANDB_FLAG) $(IMAGE) bash

# Real training (mount the dataset into ./data or override DATA_DIR=/path/to/data)
train:
	$(DOCKER) run $(RUN_BASE) $(WANDB_FLAG) -e PYTHONPATH=/workspace -e DATA_DIR=$(DATA_DIR) $(IMAGE) \
		python scripts/train.py data.use_fake=false data.data_dir=/workspace/$(DATA_DIR) $(ARGS)

# 1-epoch smoke test on FAKE data (works out-of-the-box, logs to W&B if key is set; otherwise falls back to CSV)
train-fake:
	$(DOCKER) run $(RUN_BASE) $(WANDB_FLAG) -e PYTHONPATH=/workspace $(IMAGE) \
		python scripts/train.py data.use_fake=true train.max_epochs=1 $(ARGS)

# Evaluate trained model on test set
evaluate:
	$(DOCKER) run $(RUN_BASE) $(WANDB_FLAG) -e PYTHONPATH=/workspace -e DATA_DIR=$(DATA_DIR) $(IMAGE) \
		python scripts/evaluate.py data.use_fake=false data.data_dir=/workspace/$(DATA_DIR) $(ARGS)

# Evaluate on fake test data (for testing the evaluation pipeline)
evaluate-fake:
	$(DOCKER) run $(RUN_BASE) $(WANDB_FLAG) -e PYTHONPATH=/workspace $(IMAGE) \
		python scripts/evaluate.py data.use_fake=true $(ARGS)

# Demo app (Gradio) on localhost:PORT
demo:
	$(DOCKER) run $(RUN_BASE) -p $(PORT):$(PORT) $(WANDB_FLAG) -e PYTHONPATH=/workspace -e GRADIO_SERVER_NAME=0.0.0.0 $(IMAGE) \
		python demo/app.py --host 0.0.0.0 --port $(PORT) --share
