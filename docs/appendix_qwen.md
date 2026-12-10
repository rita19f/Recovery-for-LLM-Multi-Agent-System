# Appendix: small self-hosted model (Qwen3-8B)

A one-repetition check of whether the main findings hold for a small open
model. It reruns every run of `configs/suite_batch.json` once with
`Qwen/Qwen3-8B-FP8`, one batch per tier: easy (44 runs,
`configs/appendix_qwen_batch.json`), medium (32,
`configs/appendix_qwen_medium_batch.json`) and hard (25,
`configs/appendix_qwen_hard_batch.json`), written by
`scripts/build_appendix_qwen_batch.py --tier <tier>`. Maps, faults and harness
defaults are the suite's. All three ran on 2026-12-08/09 (easy from commit
74cdd29, medium and hard from 7864c8a; the code is the same).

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
- One repetition, so results are indicative, not compared statistically with
  the main runs. Latency reflects one shared GPU.
- With up to 20 concurrent requests on that GPU, 9 easy and medium runs
  exceeded the default 1 h process timeout. They were resumed, and hard was
  run, with `--process-timeout 14400`; two hard runs hit 4 h as well and were
  resumed once with the GPU otherwise idle. Every run ended with a result; a
  resumed run is a fresh sample, since decoding is not greedy.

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

Resume timed-out runs with `--resume <batch directory> --process-timeout
14400` from a checkout of the commit the batch recorded. Terminate the
instance and delete its volume afterwards.

## Results

Aggregates: `results/summaries/suite/qwen3-8b/` (all three batches); raw
records: `results/logs/appendix-qwen3-8b/` (sanitized archive). GLM and
DeepSeek figures are from `results/summaries/suite/{glm,deepseek}/` (three
repetitions). Goal rates for primary faults count every planned run, so model
errors count as failures.

| Tier | Clean goal rate, Qwen / GLM / DeepSeek | Model errors, % of runs | Qwen, primary faults: no recovery / full restart / D3 |
|---|---|---|---|
| Easy | 93% / 98% / 100% | 9% / 2% / 0% | 40% / 73% / 80% |
| Medium | 22% / 89% / 70% | 34% / 4% / 0% | 22% / 0% / 11% |
| Hard | 17% / 72% / 83% | 32% / 9% / 0% | 17% / 17% / 33% |

- On easy maps the main result holds: D3 reaches the goal at least as often
  as full restart and uses 79% of its calls (GLM 81%, DeepSeek 80%).
- From medium on, the 8B model fails the clean task, so recovery has little
  to work with. Model errors are mostly plans still invalid after two repairs
  (walls, off-grid moves, unknown dependency IDs) and messages over the fact
  limit.
- Thinking makes calls long: over all recorded calls, the median call
  produces 1,375 / 2,639 / 3,166 completion tokens and takes 66 / 112 / 118 s
  by tier on the shared GPU.

`scripts/plot_success_heatmap.py` draws goal rates by tier for all four models
as heatmaps: clean, and primary faults under no recovery, full restart and D3
(labelled SR-S, as in the report;
`results/summaries/suite/success_heatmap.{pdf,png}`).

Cost: about 10 GPU-hours on `g5.xlarge` (about $10 of course credit).
