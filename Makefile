PY ?= python
CFG ?= ./config.yaml
DATA_LONG ?= ./outputs/m5_long.parquet
RUN_DIR ?= ./outputs/tft_run

.PHONY: setup gpu pip-setup data train wrmsse mint backtest simulate all clean

setup:
	conda env create -f environment.yml || echo "env may exist"
	@echo "conda activate hfclean"


data:
	$(PY) src/prepare_data.py --data_dir ./m5 --out $(DATA_LONG)

train:
	$(PY) src/train_tft.py --cfg $(CFG) --data $(DATA_LONG) --save_dir $(RUN_DIR)

wrmsse:
	$(PY) src/metrics_wrmsse.py --data $(DATA_LONG) --pred $(RUN_DIR)/val_preds.parquet --pred_len 28

mint:
	$(PY) src/reconcile_mint.py --data $(DATA_LONG) --pred $(RUN_DIR)/val_preds.parquet --out $(RUN_DIR)/val_preds_mint.parquet --pred_len 28
	$(PY) src/metrics_wrmsse.py --data $(DATA_LONG) --pred $(RUN_DIR)/val_preds_mint.parquet --pred_len 28

backtest:
	$(PY) src/backtest.py --cfg $(CFG) --data $(DATA_LONG) --save_root ./outputs/backtest

simulate:
	$(PY) src/inventory_sim.py --data $(DATA_LONG) --pred $(RUN_DIR)/val_preds_mint.parquet --cu 3 --co 1

all: data train wrmsse mint simulate

clean:
	rm -rf outputs/*
