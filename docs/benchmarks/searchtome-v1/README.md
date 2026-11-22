# SearchTome v1 experiment artifacts

See the [results](../../searchtome-v1-results.md), the
[protocol](../../searchtome-v1-protocol.md), its
[phase 2 addendum](../../searchtome-v1-phase2-addendum.md) and the
[dataset card](../../../datasets/searchtome-v1/README.md). Protocol, addendum,
configuration and code were frozen in commit `d5b64df` before any test question was
scored.

## What is here

| Path | Content |
|---|---|
| `test/` | The eight systems of the frozen test plan, 6,005 questions each, scored once |
| `dev/` | All 17 development runs, 1,056 questions each, including the runs that were not selected |
| `training/` | One training log per book for adapters `a0`, `a1` and `a3` on both base models |
| `manifest.json` | SHA-256 and size of every file, the configuration hash and the hashes of the 36 adapters |

For each run, `<run>.jsonl` has one row per question: its id, the index of the gold
leaf section, the ranked leaf indexes and the metrics. Generative systems add the
generated text, whether it parsed, the number of entries that match no section and
STAIR's strict exact-match metrics. `<run>.meta.json` records the system, model,
adapter, wall time, library versions and GPU. `summary.json` holds the averages and
the paired bootstrap comparisons against `bm25_content` and `e5_content`. Run names
are `system__model__adapter`.

Each training log lists the training loss at every step, the validation loss at
every evaluation and the kept step. The `a3` logs add the exact-match validation
accuracy that their selection rule uses. The training-log findings in the addendum
come from these files.

Not here: the SearchTome data, which is fetched separately, and the adapter weights
(140 MB each for `Qwen/Qwen3-1.7B`). The adapters can be retrained with the commands
below. Training is seeded, but bit-identical retraining on other hardware has not
been verified, so retrained adapters may not match the recorded hashes.

## Verify

No model, GPU or dataset copy is needed:

```sh
python scripts/verify_searchtome_v1.py
```

It checks every file against the manifest, recomputes the averages of all 25 runs
from their rows, and recomputes the pre-declared comparison of the primary system
with `bm25_content` on the test split. The summaries can also be regenerated in
place with `python scripts/run_searchtome_v1.py summarize --split test --output
docs/benchmarks/searchtome-v1`.

## Reproduce

After fetching the pinned dataset as the dataset card describes:

```sh
python scripts/run_searchtome_v1.py check
python scripts/run_searchtome_v1.py train --model Qwen/Qwen3-1.7B --adapter a3
python scripts/run_searchtome_v1.py run --system bm25_content --split test
python scripts/run_searchtome_v1.py run --system stair_lora_generate --model Qwen/Qwen3-1.7B --adapter a3 --split test
python scripts/run_searchtome_v1.py summarize --split test
```

Runs write to `data/runs/searchtome-v1/` and never overwrite an existing run. The
model systems need PyTorch, Transformers and PEFT; the versions used are in each
`.meta.json`.

## License

The rows of generative systems contain section titles from SearchTome, so these
result files are derivatives under **CC BY-SA 4.0**, with the attribution given in
the dataset card. The other files contain only indexes and numbers.
