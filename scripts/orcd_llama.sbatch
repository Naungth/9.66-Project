#!/bin/bash
# Run the MSA + BMA pipeline with Llama-3.1-70B-Instruct (the model used by Wong et al., 2025)
# served by vLLM on one ORCD (Engaging) GPU node. Submit from the repo root:
#
#     sbatch scripts/orcd_llama.sbatch
#
# Before the first run:
#   1. Accept the Llama 3.1 license at https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct
#      and create a Hugging Face read token; put it in ~/.hf_token (one line, chmod 600).
#   2. Create the environment once (on a login node):
#        python -m venv ~/venvs/msa && source ~/venvs/msa/bin/activate
#        pip install vllm numpy scipy pandas matplotlib scikit-learn
#        cd <repo> && npm install          # WebPPL
#   3. Set the partition below to a GPU partition you can use (`sinfo -o "%P %G"` lists them).
#
# Llama-3.1-70B in bf16 needs ~140 GB of GPU memory for weights alone: use 4 x 80 GB GPUs
# (TP=4), or 2 x 80 GB with an FP8 checkpoint (set MODEL to an FP8 variant and TP=2; it is
# still served under the name meta-llama/Llama-3.1-70B-Instruct, so say so in the write-up).
#
# Everything is cached and resumable: if the job hits its time limit, just submit it again.

#SBATCH --job-name=msa-llama
#SBATCH --partition=CHANGE_ME_GPU_PARTITION
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
mkdir -p logs tmp

MODEL=${MODEL:-meta-llama/Llama-3.1-70B-Instruct}
TP=${TP:-4}
PORT=${PORT:-8000}
K=${K:-10}
WORKERS=${WORKERS:-16}        # concurrent requests; vLLM batches them on the GPUs

source ~/venvs/msa/bin/activate
export HF_TOKEN=$(cat ~/.hf_token)
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

# Longest prompt (new-consideration vignettes, 4 few-shot examples) is ~26k tokens,
# plus up to 8k output tokens, so 40k context is enough.
vllm serve "$MODEL" --tensor-parallel-size "$TP" --max-model-len 40960 \
    --served-model-name meta-llama/Llama-3.1-70B-Instruct \
    --enable-prefix-caching --port "$PORT" > "logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "waiting for vLLM to load $MODEL ..."
until curl -sf "http://localhost:$PORT/v1/models" > /dev/null; do
    if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM exited; see logs/vllm-$SLURM_JOB_ID.log"; exit 1; fi
    sleep 20
done
echo "vLLM is up"

export MSA_BACKEND=vllm
export MSA_LLM=llama
export MSA_VLLM_URL="http://localhost:$PORT/v1"

python src/run_msa.py "$K" "$WORKERS"     # programs  -> data/programs-llama/
python src/baseline_llm.py                 # LLM-only  -> results/llama/llm_baseline.json
python src/analysis.py                     # summary + figures -> results/llama/
