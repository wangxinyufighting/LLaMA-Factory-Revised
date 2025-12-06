#!/bin/bash
set -e

# Configuration
N_OUTER=10
MODEL_NAME="Qwen2.5-3B-Instruct"
TS=$(date '+%Y_%m_%d-%H:%M:%S') 
EXPERIMENT_NAME=iGSM-iterative-sft-loop
SAVE_PATH="saves/$EXPERIMENT_NAME/$TS"

# Ensure output directory exists
mkdir -p $SAVE_PATH

cp "$0" "$SAVE_PATH/$(basename "$0")"

# Loop for each iteration
for ((i=0; i<N_OUTER; i++)); do
    echo "=================================================="
    echo "Starting Iteration $i / $N_OUTER"
    echo "=================================================="
    
    # Set the environment variable to control the specific iteration in workflow.py
    export ITERATION_STEP=$i
    
    # Run LLaMA-Factory training
    # Note: You need to replace the arguments below with your actual configuration.
    # This is a template based on your previous scripts but adapted for LLaMA-Factory CLI.
    
    CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 llamafactory-cli train \
        --stage sft \
        --do_train True\
        --deepspeed examples/deepspeed/ds_z3_config.json\
        --model_name_or_path /gemini/space/model_zoo/$MODEL_NAME \
        --dataset iGSM_train_16 \
        --template qwen \
        --cutoff_len 2048 \
        --finetuning_type full \
        --output_dir $SAVE_PATH \
        --overwrite_output_dir True \
        --per_device_train_batch_size 32 \
        --gradient_accumulation_steps 4 \
        --lr_scheduler_type cosine \
        --logging_steps 5 \
        --save_steps 100 \
        --learning_rate 5e-5 \
        --num_train_epochs 3.0 \
        --plot_loss True \
        --bf16 \
        --n_outer $N_OUTER \
        --base_q_weight 0.6 \
        --q_learning_rate 1e-6 \
        --p_learning_rate 5e-6 \
        --loss_type both \
        --sft_num_train_epochs_per_outer 3 \
        --p_num_train_epochs_per_outer 3 \
        --stage2_per_device_train_batch_size 10 \
        --target_type_geome_or_arith_mean arith
        
    # Check if the run was successful
    if [ $? -ne 0 ]; then
        echo "Iteration $i failed!"
        exit 1
    fi
    
    echo "Iteration $i completed successfully."
    echo "Cleaning up system memory..."
    sync && echo 3 > /proc/sys/vm/drop_caches || true
    sleep 5
done

echo "All iterations completed."