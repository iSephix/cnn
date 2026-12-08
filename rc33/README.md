# RC33 — Spatial binding

RC33 changes the available operations in the Concept Engine. Two renderers convert a mark's position or count into an index, then resolve that index against the current grid.

| Operator | Geometric rule | New public solve |
| --- | --- | --- |
| Stencil palette | Cycle through a visible color key inside each sloped stencil. The paint phase advances with the leading edge and stops when the edge stops. | ARC-AGI-1 `b457fec5` |
| Ranked rails | Count the marks of each hue, use that count to index same-hue rails in descending length, and paint the selected rail. Abstain on a tied rank. | ARC-AGI-2 `97d7923e` |

The engine tests each renderer in the four rotations of the grid. A prediction must reproduce every demonstration, apply to every query, and agree with any other applicable exact explanation. Inference also checks that every query is unlabeled. The overlay submits the candidate in the second attempt when the previous pair does not already cover it.

## Public development experiment

| Benchmark | Inherited engine | With RC33 | New full solves |
| --- | ---: | ---: | ---: |
| ARC-AGI-1 | 266/400 | **267/400** | 1 |
| ARC-AGI-2 | 3/120 | **4/120** | 1 |

The complete 400-task ARC-AGI-1 scan and 120-task ARC-AGI-2 scan each admitted exactly one candidate. A fresh replay of the inherited RC31 pipeline missed both tasks. With the new overlay, both tasks passed on the second attempt. Each rule also predicted all three demonstrations in leave-one-out replay with the other two examples. No other task can be affected by the new overlay on these splits.

The totals use the recorded [RC27 scores](../rc27/results) and differential replay. RC28 added `33b52de3` on ARC-AGI-1, which a fresh RC31 replay confirmed. The RC29 scan admitted no candidate. All four eligible RC30 overlays on ARC-AGI-1 retained an already-correct first attempt, and ARC-AGI-2 had no eligible overlay. RC31 can only replace duplicated guesses. Its sole potential additional full solve, `c92b942c`, still missed when replayed with the inherited runner. This experiment ran the inherited runner on the cases relevant to the score change.

The rules were developed from public demonstrations. Query answers were removed before inference and used by the scorer after prediction. A separate scan of the public training splits found one match, another copy of `b457fec5` in ARC-AGI-2 training. That copy does not add evidence of transfer to another task. Private performance and leaderboard standing require an independent evaluation.

## Reproduce

Run from the repository root with Node.js, Python, NumPy, SciPy, scikit-learn, and threadpoolctl. The datasets were ARC-AGI-1 at `399030444e0ab0cc8b4e199870fb20b863846f34` and ARC-AGI-2 at `f3283f727488ad98fe575ea6a5ac981e4a188e49`.

```sh
python3 -m unittest rc28.test rc29.test rc30.test rc31.test rc32.test rc33.test
node run.js strip ARC_EVAL BLIND_DIR
python3 -m rc33.predict BLIND_DIR CANDIDATES_JSON
bash rc33/predict.sh BLIND_DIR PREDICTIONS_JSON BUILD_CACHE
node run.js score ARC_EVAL SCORES_JSON PREDICTIONS_JSON
```

With `--baseline BASELINE_JSON`, `rc33.predict` overlays candidates on an existing two-attempt submission. For a faster differential check, scan the full blind split, then run `rc31/predict.sh` and `rc33/predict.sh` on the task files named by the scan. Use `run.js score` on the corresponding subset of the original evaluation directory for both predictions.
