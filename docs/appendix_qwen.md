# Appendix: small self-hosted model (Qwen3-8B)

A one-repetition check of whether the main findings hold for a small open
model. It reruns every run of `configs/suite_batch.json` once with
`Qwen/Qwen3-8B-FP8`, one batch per tier so each fits the course's $3 daily AWS
limit: easy (44 runs, `configs/appendix_qwen_batch.json`), medium (32,
`configs/appendix_qwen_medium_batch.json`) and hard (25,
`configs/appendix_qwen_hard_batch.json`), written by
`scripts/build_appendix_qwen_batch.py --tier <tier>`. Maps, faults and harness
defaults are the suite's. Easy and medium ran on 2026-12-08, hard the next day
after the instance was stopped and started again.

## Differences from the main runs

- Model served by vLLM on one EC2 `g5.xlarge` (NVIDIA A10G, 24 GB) instead of
  TritonAI.
- Thinking on (`LLM_REASONING_EFFORT=low` maps to `enable_thinking: true`;
  Qwen3 has no effort levels). JSON output is forced with
  `response_format: json_object`, as on TritonAI.
- Sampling follows the model's `generation_config` (temperature 0.6, top-p
  0.95, top-k 20) instead of temperature 0, because greedy decoding makes
  Qwen3's thinking mode repeat itself.
- Every call kind gets the 8,192 / 16,384 completion-token limits that
  reasoning plans get on TritonAI, and the request timeout is 900 s.
- One repetition and only the easy tier, so results are indicative, not
  compared statistically with the main runs. Latency reflects one shared GPU.

## Reproduce

On the instance (Deep Learning OSS Nvidia Driver AMI, PyTorch, Ubuntu):

```bash
uv venv ~/vllm-env --python 3.12 && source ~/vllm-env/bin/activate
uv pip install vllm            # the run used vLLM 0.35.0
vllm serve Qwen/Qwen3-8B-FP8 --host 127.0.0.1 --port 8000 \
  --api-key "$VLLM_API_KEY" --reasoning-parser qwen3 \
  --generation-config auto --max-model-len 32768 \
  --gpu-memory-utilization 0.92 --max-num-seqs 16
```

On the machine running the harness, forward the port and run the batch:

```bash
ssh -N -L 8000:127.0.0.1:8000 ubuntu@<instance-ip> &
export LLM_CHAT_COMPLETIONS_URL=http://127.0.0.1:8000/v1/chat/completions
export LLM_API_KEY=$VLLM_API_KEY LLM_MODEL=Qwen/Qwen3-8B-FP8 LLM_REASONING_EFFORT=low
python scripts/run_batch.py configs/appendix_qwen_batch.json --backend llm \
  --jobs 10 --output-root results/batches/appendix-qwen3-8b-easy --execute
# likewise appendix_qwen_medium_batch.json -> appendix-qwen3-8b-medium and
# appendix_qwen_hard_batch.json -> appendix-qwen3-8b-hard
```

Terminate the instance and delete its volume afterwards.
