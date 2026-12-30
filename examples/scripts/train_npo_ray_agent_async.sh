#!/bin/bash
# Nesterov Policy Optimization (NPO): stable asynchronous off-policy RL
# (paper: https://arxiv.org/abs/2612.41057, repo: https://github.com/callsys/NPO).
#
# NPO replaces PPO's clipped importance ratio with a ratio-free mirror-descent objective tethered
# to a moving Nesterov lookahead anchor phi = alpha * theta + (1 - alpha) * m, where m is a CPU
# FP32 slow average of the actor parameters (m <- beta * m + (1 - beta) * theta):
#   --actor.policy_loss_type npo          NPO centered log-ratio + 0.5 * Var_mu[log(pi/phi)] loss
#   --actor.npo_beta 0.99                 slow-average decay beta
#   --actor.npo_alpha 0.9                 lookahead coefficient alpha
#   --actor.loss_agg_mode token-mean      global token-mean aggregation
#   --rollout.topk_logprobs 128           capture top-128 sampler logprobs + tail bucket from vLLM
#   --algo.kl.init_coef 0                 no frozen reference model or extra KL penalty
#   --algo.advantage.estimator dr_grpo    group-centered reward advantage (no std whitening)
#   --train.max_epochs 1                  one optimizer step per rollout batch
#
# 8 GPUs: 4 DeepSpeed ZeRO-2 actor + 4 vLLM engines (async queue).

SCRIPT_DIR="$(dirname "$0")"
WORK_DIR=$(cd "$SCRIPT_DIR/../.." && pwd)

set -x

MODEL_PATH="${MODEL_PATH:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}"
DATASET_PATH="${DATASET_PATH:-zhuzilin/dapo-math-17k}"
SAVE_PATH="${SAVE_PATH:-${WORK_DIR}/exp/npo-r1d-1.5b}"
REWARD_FUNC_PATH="examples/python/math_reward_func.py"

CKPT_ARGS=(
   --actor.model_name_or_path "${MODEL_PATH}"
   --ckpt.load_enable

   --ckpt.output_dir "${SAVE_PATH}"
   --ckpt.path "${SAVE_PATH}/ckpt"
   --ckpt.save_hf
   --ckpt.max_num 3
   --ckpt.save_steps 50
)

ROLLOUT_ARGS=(
   --reward.remote_url "${REWARD_FUNC_PATH}"

   --data.prompt_dataset "${DATASET_PATH}"
   --data.input_key prompt
   --data.label_key label
   --data.apply_chat_template
   --data.max_len 9216
   --rollout.max_new_tokens 8192
   --rollout.temperature 1.0
   --rollout.top_p 1.0
   --rollout.topk_logprobs 128
   --ds.packing_samples

   --rollout.batch_size 32
   --rollout.n_samples_per_prompt 8
   --rollout.micro_batch_size 1
   --train.batch_size 256
   --train.micro_batch_size 1
   --train.max_epochs 1
   --train.num_episodes 20
   --data.max_samples 128000
)

ENGINE_ARGS=(
   --train.async_enable
   --train.async_queue_size 2

   --actor.num_nodes 1
   --actor.num_gpus_per_node 4
   --vllm.num_engines 4
   --vllm.tensor_parallel_size 1
   --vllm.gpu_memory_utilization 0.9

   --ds.zero_stage 2
   --actor.gradient_checkpointing_enable
   --ds.param_dtype bf16
)

OPTIMIZER_ARGS=(
   --actor.policy_loss_type npo
   --actor.npo_beta 0.99
   --actor.npo_alpha 0.9
   --actor.loss_agg_mode token-mean
   --algo.advantage.estimator dr_grpo
   --algo.kl.init_coef 0
   --actor.adam.lr 3e-6
   --actor.adam.weight_decay 0.0
)

LOG_ARGS=(
   --logger.tensorboard_dir "${SAVE_PATH}/runs"
   --logger.logging_steps 1
   --eval.steps -1
)

ray job submit --address="http://127.0.0.1:8265" \
   -- python3 -m openrlhf.cli.train_ppo_ray \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${ENGINE_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${LOG_ARGS[@]}"
