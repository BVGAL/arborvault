# SearchTome v1 fusion artifacts

See the [results](../../searchtome-v1-fusion-results.md) and the
[phase 3 addendum](../../searchtome-v1-phase3-addendum.md), which holds the plan and
the development log. The plan, the configuration and the code were frozen in commit
`9b848b0` and pushed before the fused test was scored.

## What is here

| Path | Content |
|---|---|
| `dev/` | The four combinations at their selected `k` on the 1,056 development questions, and `summary.json` with the whole declared grid, the selection and the gate |
| `test/` | The same four combinations on the 6,005 test questions, scored once, and `summary.json` with the two pre-declared comparisons |
| `manifest.json` | SHA-256 and size of every file, the configuration hash, the hash of the phase 2 manifest, and the times of the freeze and of the test |

Each `<combination>__k<k>.jsonl` has one row per question: its id, its book
(`domain`), the index of the gold leaf section, the ten highest fused leaf indexes
(eight for education, which has eight leaves) and the metrics. The rows are
functions of the published [phase 2 rows](../searchtome-v1/README.md) and of
[`configs/searchtome-v1-fusion.json`](../../../configs/searchtome-v1-fusion.json):
they contain no text, only indexes and numbers.

In each `summary.json`, every system has its macro, micro and per-book averages
and, under `versus_<label>`, its paired comparison in Recall@1 and Recall@3 with
each of five baselines other than itself: `reference` (here `e5_content`),
`e5_content`, `bm25_content`, `control` (`rrf_e5_bm25`) and `pair`
(`rrf_e5_stair`). The test summary records the two verdicts as `primary` and
`secondary_control`.

## Verify

After `pip install -c constraints.txt -e '.[dev]'` from the repository root, no
model, GPU or dataset copy is needed:

```sh
python scripts/verify_searchtome_fusion.py
```

It checks every file against the manifest, recomputes all eight fused files from
the phase 2 rows, their averages, the development gate and the two test
comparisons.

## Reproduce

With the package installed, the fusion needs only this repository:

```sh
python scripts/run_searchtome_fusion.py dev --output data/runs/fusion-check
python scripts/run_searchtome_fusion.py test --output data/runs/fusion-check
```

`dev` scores the declared grid and applies the selection rules. `test` refuses to
run unless the plan in the configuration equals that selection and the development
gate is passed, then scores the four selected combinations. Both write to the
`--output` folder and refuse to overwrite an existing run.

## License

The fused rows hold indexes and numbers only. They derive from the phase 2 rows,
whose license notes are in the [phase 2 artifacts](../searchtome-v1/README.md).
