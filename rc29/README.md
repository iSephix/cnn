# RC29 — Constraint search and acquisition

RC29 searches one shared grammar for object movement and copying. A program selects same-color connected objects and places them using a translation in a local, canvas, foreground, or object-relative frame. It can turn the placement frame and the object's footprint independently.

For each demonstrated object, the engine finds every exact occurrence of its colored footprint on the target. Each occurrence gives an admissible displacement. The engine intersects those displacement sets, starting with the smallest, before rendering full candidate programs. It groups surviving programs by their predictions across all queries. The ARC entry point requires a complete search, agreement on the query outputs, and exact prediction of every held-out demonstration.

## Learned constraints

Acquisition examines every exact explanation of a solved source task and records relations that all those explanations imply. It can infer a relative square orientation and an affine relation between the two displacement components. Repeated relations become executable search preferences. Hypotheses outside the preferences remain available within the search budget.

The included model comes from 60 generated canvas and foreground tasks. It learned that the two turns agree in 60/60 source tasks and that the row and column shifts agree in 59/60. Another 60 source tasks yielded a half-turn difference and the displacement relation `column = 1 - row`, each supported in 60/60. Neither acquisition set contains the held-out pivot families.

## Results

A work unit is one template expansion or one exact program verification. Forward search uses one object occurrence as a seed. Propagation and learned search use all demonstrated objects. The CPU-time control includes problem preparation and search.

| Generated holdout at 64 work units | Forward pool | Propagated pool | Pool with learned constraints |
| --- | ---: | ---: | ---: |
| Rotation or copying around an object | 0/40 | 0/40 | 40/40 |
| Different footprint and placement turns | 0/20 | 5/20 | 0/20 with the original cards; 20/20 with adapted cards |

Pool coverage means a surviving program gives the correct outputs. The 64-unit searches above did not fully enumerate the hypotheses for those predictions, so none of those candidates was certified at that budget.

At 6,000 work units, every search mode certified all 60 holdout predictions. Propagation reduced exact program checks from 10,863 to 80. In one local run with 10 ms of process CPU time per task, forward search certified 24/60 and propagation certified 60/60. Timing varies by machine. The acquisition result measures transfer within the generated object-program grammar.

An exhaustive candidate scan on the public ARC evaluations found no exact fits on ARC-AGI-1 (400 tasks) or ARC-AGI-2 (120 tasks) within the current grammar. The grammar currently requires fixed output dimensions, preserves each moved object's color and footprint, and prohibits overlapping objects.

## Run

From the repository root:

```sh
python3 -m unittest rc28.test rc29.test
python3 -m rc29.benchmark
python3 -m rc29.acquire ACQUISITION_TASKS MODEL_JSON
python3 -m rc29.predict BLIND_TASKS RC28_PREDICTIONS OUTPUT_JSON --audit RC29_AUDIT
bash rc29/predict.sh BLIND_TASKS OUTPUT_JSON BUILD_CACHE
```

The acquisition command uses only the labeled demonstrations in each task. The predictor receives unlabeled queries. To compare search strategies, run `rc29.predict` with `--mode forward`, `--mode constraint`, or `--mode learned`. Supply another trained model with `--model MODEL_JSON`.
