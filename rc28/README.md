# RC28 — Exact inference from partial observations

RC28 adds two executable grid concepts to RC27. A translation lattice groups cells by the residues under two translation vectors, including skewed repeats. Its smallest demonstrated lattice must reconstruct every held-out demonstration before it can fill an unlabeled query. Each erased cell needs a visible witness in its class, and all fitted lattices must agree. The second concept indexes identical objects in an affine grid and colors them from a legend. It requires exact row and column spacing and agreement among the fitted orientations. The selector keeps RC27's first attempt and can use a verified reconstruction for the second.

The number-theory transfer is the reduction of a global search to exact local constraints after a change of coordinates. The arithmetic solver applies the same idea to hidden integer bases. It cancels shared monomial factors, compresses shared powers into coordinates, eliminates a variable when possible, and uses modular residues to rule out candidates before checking the original equations over the integers. It returns every satisfying pair within a stated bound. General systems without a supported elimination step use exhaustive search. No conjecture or complete collision catalogue is required.

## Measurements

| Controlled experiment | Result |
| --- | ---: |
| Hidden bases recovered across four generated families | 128/128 |
| Signs of previously unobserved expressions predicted | 1,024/1,024 |
| Exact candidate checks after filtering per task | 1 |
| Pair checks per task for full enumeration of the same box | 16,769,025 |
| Short skewed grids reconstructed by the full lattice model | 48/48 |
| Short skewed grids reconstructed by the axis-aligned ablation | 18/48 |

The exact-check count excludes modular work. The generated equations were designed to be identifiable and do not estimate the success rate on arbitrary polynomial systems. On the active inference task, 128 possible worlds remained after the initial equality. On the same threshold probes, the worst case dropped from 127 equality-only observations to seven ordered comparisons. Average counts were 64.49 and 5.57. The test measures what the feedback reveals for this probe set.

On public ARC-AGI-1, the new generators gave correct complete candidates for `33b52de3` and `c663677b`. The latter was already solved by RC27 on its first attempt. RC28 had no eligible new candidate on the 120 public ARC-AGI-2 evaluation tasks. The affine legend concept was developed using public ARC-AGI-1 demonstrations, so its public-split gain is a development result.

## Run

From the repository root:

```sh
python3 -m unittest rc28.test
python3 -m rc28.benchmark
bash rc28/predict.sh BLIND_TASK_DIR OUTPUT_JSON BUILD_CACHE
python3 -m rc28.predict BLIND_TASK_DIR RC27_PREDICTIONS OUTPUT_JSON --audit RC28_CARDS_JSON
python3 -m rc28.arithmetic EQUATIONS_JSON
```

Arithmetic input takes a positive base bound, a list of polynomials equated to zero, and an optional list of polynomials whose signs to predict. Each term is an array containing its coefficient and the exponents of the two bases. Both bases range from 2 through the bound. A null query sign means the feasible bases disagree or there are no feasible bases. Here are the original two observations with a held-out query:

```json
{
  "bound": 4096,
  "equalities": [
    [[1, 0, 0], [1, 0, 1], [-2, 1, 0]],
    [[1, 0, 0], [1, 2, 0], [-1, 1, 0], [-1, 0, 1]]
  ],
  "queries": [[[1, 2, 0], [-1, 0, 1], [-1, 0, 0]]]
}
```
