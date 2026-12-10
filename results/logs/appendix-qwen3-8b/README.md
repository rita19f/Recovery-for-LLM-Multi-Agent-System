# Appendix Qwen3-8B logs

`appendix-qwen3-8b-v1.tar.gz` holds the complete raw records of the appendix
runs with self-hosted `Qwen/Qwen3-8B-FP8` (one repetition per tier, 101 runs):
per-run configurations, model-call records, artifacts, events, episode
summaries, run errors, and each batch's state, summary and runner logs
(`batch.log` for the first invocation, `batch-resume1.log` for the resume of
infrastructure timeouts). `appendix-qwen3-8b-vllm/` holds the vLLM server logs.

| Batch directory | Runs | Code commit |
|---|---|---|
| `appendix-qwen3-8b-easy` | 44 | `74cdd29` |
| `appendix-qwen3-8b-medium` | 32 | `7864c8a` |
| `appendix-qwen3-8b-hard` | 25 | `7864c8a` |

The archive is a sanitized copy of the original output, made the same way as
the suite logs. Local paths below the repository root (including the temporary
checkout of `74cdd29` used to resume easy) were replaced with `${REPO_ROOT}`,
and the remaining user-home prefix with `${USER_HOME}`. Experimental events,
model inputs and outputs, metrics, and usage values were not changed. Before
publication, the archive was scanned for the configured API key and for common
key and authorization-header patterns. Run metadata, serving settings and map
hashes are in `appendix-qwen3-8b-v1.provenance.json`.

Verify and extract the archive, then restore the repository path:
`aggregate_results.py` opens each run's files through the absolute paths in
`batch-summary.json`.

```bash
cd results/logs/appendix-qwen3-8b
shasum -a 256 -c appendix-qwen3-8b-v1.sha256
mkdir -p ../../batches
tar -xzf appendix-qwen3-8b-v1.tar.gz -C ../../batches
cd ../../..
python - <<'EOF'
from pathlib import Path
for p in Path("results/batches").glob("appendix-qwen3-8b-*/batch-summary.json"):
    p.write_text(p.read_text().replace("${REPO_ROOT}", str(Path.cwd())))
EOF
python scripts/aggregate_results.py \
  results/batches/appendix-qwen3-8b-{easy,medium,hard}/batch-summary.json \
  --output results/summaries/suite/qwen3-8b
```

This reproduces `results/summaries/suite/qwen3-8b/` exactly.
