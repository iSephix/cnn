# RC31 — Trainable neural concept readouts

The Concept Engine now fits a small, shared nonlinear network to each task's demonstrations. The network scores each candidate paint color from its relationship to neighboring cells, object boundaries, and the task's color roles. The same color scorer can operate on a full grid, a crop, an aligned pair of panels, or a repeated view. Every emitted candidate exactly reproduces the demonstrations after training.

The recurrent variant learns one paint update and repeatedly applies it. A transition can propagate a color only from an adjacent cell. Demonstrations supply the final states, and a wavefront derives intermediate training states. Recurrence lets the same learned update travel further on a query without increasing the number of learned weights. The feedforward variant can export a numerical concept card containing its geometry, color roles, and weights for replay.

## Measurements

| ARC-AGI-1 public evaluation, 400 tasks | Correct complete candidates | Correct after held-out demonstration replay |
| --- | ---: | ---: |
| Linear readout with shared scene fields | 19 | 7 |
| Nonlinear readout with the same fields | **37** | **22** |
| Nonlinear readout with ARC-AGI-1-trained initialization | 38 | 21 |

Each optimizer allowed 65 iterations. A candidate reaches the right columns only when all query grids match. The held-out check refits the neural readout on the other demonstrations using the selected scene view, and requires a unique verified prediction. The default nonlinear head fit at least one exact program on 105 tasks. Its correct candidate for `c92b942c` had already appeared in RC27's candidate pool and was absent from RC30's two selected predictions. The neural candidate passed only one of four held-out demonstration replays. The conservative overlay kept the two distinct RC30 guesses. No additional ARC-AGI-1 solve was verified. None of the tested neural variants produced a correct complete candidate on the 120-task public ARC-AGI-2 evaluation.

The generated corridor control trained on short horizontal layouts. On 10 longer layouts that also changed palette and orientation, the recurrent model verified **10/10** complete outputs. The feedforward and linear controls found **0/10** correct candidates. On 10 longer layouts with the original palette and orientation family, the recurrent and feedforward models both verified **10/10**. These controls reuse the seeded propagation rule.

## Run

```sh
python3 -m unittest rc28.test rc29.test rc30.test rc31.test
python3 -m rc31.benchmark corridors --stress
node run.js strip ARC1_EVAL BLIND_DIR
python3 -m rc31.predict BLIND_DIR PREDICTIONS_JSON
python3 -m rc31.benchmark score ARC1_EVAL PREDICTIONS_JSON
bash rc31/predict.sh BLIND_DIR OUTPUT_JSON BUILD_CACHE
```

Use `--mode linear`, `--mode local`, `--mode stencil`, or `--mode recurrent` to run a different readout. Use `--same-shape` to skip scene geometry hypotheses. The optional RC30 overlay fills only duplicated attempts. It preserves any two distinct baseline predictions.

`python3 -m rc31.train ARC1_TRAIN INIT_JSON` learns an initialization from demonstration-only episodes. Use `--initialization INIT_JSON` with the nonlinear or recurrent readout. The evaluated checkpoint used seed 241, two rounds of 120 episodes, and 18 inner optimizer steps. Meta-training did not increase the number of correct candidates admitted by held-out replay and is opt-in.

To replay a numerical concept, run standalone prediction with `--cards`, extract a candidate's `card` object to a JSON file, and run `python3 -m rc31.card CARD_JSON INPUT_GRID_JSON`. Replay uses the saved weights directly.

Requires NumPy, SciPy, scikit-learn through the existing pipeline, and threadpoolctl. The local tests used ARC-AGI-1 at `399030444e0ab0cc8b4e199870fb20b863846f34` and ARC-AGI-2 at `f3283f727488ad98fe575ea6a5ac981e4a188e49`.
