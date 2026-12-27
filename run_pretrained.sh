#!/usr/bin/env bash
# Tune, then train models 4 and 5, one after the other. Safe to rerun after a stop.
cd "$(dirname "$0")"
mkdir -p logs
while pgrep -u "$USER" -f "^.venv/bin/python -m src.training.train_deep small_cnn" > /dev/null; do sleep 5; done
for model in efficientnet_b0 resnet50; do
  .venv/bin/python -m src.training.tune_deep "$model" > "logs/tune_$model.log" 2>&1 &&
  .venv/bin/python -m src.training.train_deep "$model" > "logs/$model.log" 2>&1
done
