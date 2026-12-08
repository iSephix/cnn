# RC32 — Recurrent program synthesis

RC32 searches over executable grid edits and scene interpretations. A recurrent network proposes each edit from the grid evidence, the previous edit, and its own hidden state. It was trained on 720 generated programs and 31 programs recovered from the official ARC-AGI-1 training demonstrations. The loss also penalizes alternatives that were executed and shown to be invalid or incompatible with a completed demonstration.

The executor checks every demonstration, derives a consistent palette map, and inverts rendering operations when all outputs provide exact witnesses. Failed partial programs supply local counterexamples to subsequent proposals. For a failed complete sketch, the repair pass reuses its executed prefix and tries replacements of the same operator type. Complete candidates carry their program and palette and can be replayed independently. Candidate selection groups by complete query predictions.

Acquisition compares program fragments, counts support once per source task, and generalizes varying arguments within the executable grammar. The checkpoint stores proposed cards and the set accepted by a separate validation suite. The full bundle reduced that suite from 11/15 to 10/15 under the 128-edit limit. None of the eight individually tested additions improved on the unaugmented policy, so the accepted set is empty.

## Results

All counts below require a single complete program prediction to correctly answer every query in a task. Top two permits two distinct program predictions. No query labels were passed to inference. Generated training, validation, and final evaluation used disjoint composition families and generator seeds.

| Evaluation | Fixed proposals | Neural proposals using root evidence | Neural proposals using live evidence |
| --- | ---: | ---: | ---: |
| Generated family holdout, 128 primitive edits per task | 38/120 | **61/120** | 57/120 |
| Same tasks, 60 ms process CPU deadline and 128-edit cap | 37/120 | 43/120 | **44/120** |
| ARC-AGI-1 public evaluation, 128 edits | 5/400 | — | 5/400 |
| ARC-AGI-2 public evaluation, 128 edits | 0/120 | — | 0/120 |

All three generated arms share the same interpreter, exact verification, and executable suffix checks. The root-only policy receives the original scene evidence even as the interpreter uses live evidence to prioritize search. The timed comparison checks the deadline between search operations and includes CPU scheduling and measurement variation.

In the one-pass code-model pilot, this assistant supplied up to two typed sketches per task from the examples and unlabeled query grids. Six cases were generated and four were official public ARC-AGI-2 tasks. Exact replay alone solved 5/10. Giving RC32 the same sketches and a cap of 32 executed primitives per task solved 6/10, all generated. The added solve came from replacing an incorrect rotation. Both arms had the same cap, while replay executed 40 primitives and repair plus search executed 320. This pilot used a restricted grammar and a fixed set of suggestions.

The RC31 hybrid trains a neural head on each of up to three shape-matched intermediate scenes. On ARC-AGI-1, composition found correct candidates on 31 tasks, including five covered by neither standalone arm at the measured settings. All five already appeared in the prior Concept Engine audit. On ARC-AGI-2 it tried 267 intermediate scenes and found zero correct candidates. The experiment did not establish an ARC-AGI frontier improvement. Its strongest result is transferring proposal ordering within the generated grammar.

## Reproduce

From the repository root, with NumPy, SciPy, scikit-learn and threadpoolctl:

```sh
python3 -m unittest rc28.test rc29.test rc30.test rc31.test rc32.test
python3 -m rc32.predict BLIND_TASK_DIR CANDIDATES_JSON
python3 -m rc32.experiment evaluate rc32/model.json --workers 4
python3 -m rc32.experiment evaluate rc32/model.json --cpu-ms 60 --workers 4
python3 -m rc32.experiment evaluate rc32/model.json --natural ARC2_EVAL --modes fixed feedback
python3 -m rc32.experiment evaluate rc32/model.json --adviser-fixture ARC2_EVAL --advice rc32/advice.json --modes proposal-only advised --budget 32
python3 -m rc32.hybrid rc32/model.json ARC2_EVAL HYBRID_REPORT_JSON
python3 -m rc32.experiment train MODEL_JSON --natural ARC1_TRAIN
```

A primitive edit is one invocation of a typed operation across a task's grids. Multi-step cards spend one unit per executed operation. Memoized repair prefixes spend no additional units. The checkpoint packs its arrays losslessly as float32. The natural checks used ARC-AGI-1 at `399030444e0ab0cc8b4e199870fb20b863846f34` and ARC-AGI-2 at `f3283f727488ad98fe575ea6a5ac981e4a188e49`.
