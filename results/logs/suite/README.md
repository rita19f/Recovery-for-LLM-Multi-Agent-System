# Formal suite logs

One archive per model holds the complete raw records of its formal suite batch
(303 runs): per-run configurations, model-call records, artifacts, events,
episode summaries, run errors, the batch state and summary, and the runner log
(`batch.log`).

| Archive | Model | Code commit |
|---|---|---|
| `suite-glm-v1.tar.gz` | `api-glm-5.3-flash` | `9b91a28` |
| `suite-deepseek-v1.tar.gz` | `api-deepseek-4.1-flash` | `d25da6f` |
| `suite-muse-v1.tar.gz` | `api-muse-glimmer-30b` | `ce91eed` |

The archives are sanitized copies of the original output, made the same way as
the Phase 1 logs. Local paths below the repository root were replaced with
`${REPO_ROOT}`, and any remaining user-home prefix was replaced with
`${USER_HOME}`. Experimental events, model inputs and outputs, metrics, and
usage values were not changed. Before publication, the archives were scanned
for the configured API keys and for common key and authorization-header
patterns. Run metadata and map hashes are in the `.provenance.json` files.

Verify the archives and extract them to where the analysis script looks:

```bash
cd results/logs/suite
shasum -a 256 -c *.sha256
mkdir -p ../../batches
for f in *.tar.gz; do tar -xzf "$f" -C ../../batches; done
cd ../../..
python scripts/analyze_suite.py
```

Rerunning the analysis on the extracted archives reproduces `results/analysis/`
exactly.
