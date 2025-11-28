#!/bin/bash
MODEL_NAME=$1
DATASET_NAME=$2
TOKEN=$3
NUM_SAMPLES=$4

echo "Running training ..."
python3 src/main_iseal.py \
  --model $MODEL_NAME \
  --dataset $DATASET_NAME \
  --login_token $TOKEN \
  --num_samples $NUM_SAMPLES

echo "Running SuperGLUE evaluation ..."
python3 src/main_eval.py --model $MODEL_NAME
