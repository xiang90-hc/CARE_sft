#!/bin/bash
#SBATCH --job-name=care-sft
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --partition=a100-40gb,a100-80gb
#SBATCH --constraint=n|j
#SBATCH --account=statdept 
#SBATCH --qos=standby

module load conda 
conda activate llm 

export NUM_GPUS=$(echo $SLURM_JOB_GPUS | tr "," "\n" | wc -l)

echo "Job started on $(hostname) with $NUM_GPUS GPUs"

if [ $NUM_GPUS > 1 ]; then
    accelerate launch \
        --multi_gpu \
        --num_processes $NUM_GPUS \
        --mixed_precision fp16 \
        --num_machines 1 \
        --dynamo_backend no \
        CARE_SFT_NEW.py
else
    accelerate launch \
        --mixed_precision fp16 \
        --num_machines 1 \
        --dynamo_backend no \
        CARE_SFT_NEW.py
fi