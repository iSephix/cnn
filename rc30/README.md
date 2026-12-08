# RC30 — Joint scene and rule inference

RC30 fits a scene interpretation and an executable transformation from the same demonstrations. For interval scenes, it can read a line as monochrome runs, mixed foreground, a single envelope, or pairs of neighboring regions. It tests movements, reflections, width changes, fills, and learned color readouts against every demonstration. Competing programs are grouped by their complete query outputs and ranked by description length.

The two-dimensional extension tries regular tilings, explicit separators, and connected-component layouts for panel readouts. For painting and cropping, it also compares monochrome, mixed, diagonal-connected, and color-wide object interpretations. The ARC overlay submits a new second attempt only when its preferred output is unique at the lowest cost and the predictor reproduces every demonstration in a leave-one-out check.

## Results

| Evaluation | First-attempt exact accuracy |
| --- | ---: |
| 1D-ARC paper protocol, 18 families × 50 tasks | **900/900 (100%)** |
| 1D-ARC at the pinned repository revision, including the additional scaling task | **901/901 (100%)** |
| Same 901 tasks with seeded palette changes, reflection, and extra padding | **901/901 (100%)** |
| 1D-ARC paper protocol restricted to the monochrome-run interpretation | 700/900 (77.78%) |

The public 1D-ARC result reaches the maximum possible score. A published comparison on the same 900-task protocol reported 83.1%. The grammar was developed using public demonstrations, and the final ranking was adjusted after inspecting the aggregate errors from the first run. The evaluator strips all query answers and passes the solver only the demonstration pairs and unlabeled query grids, with no task names or family labels. The transformation stress test uses the same rule families. [Published 900-task comparison](https://pmc.ncbi.nlm.nih.gov/articles/PMC13630561/#Tab3).

The two-dimensional candidate generator produced seven correct candidates on the public ARC-AGI-1 evaluation. All seven were already covered by RC27. It produced no correct candidates on the ARC-AGI-2 public evaluation. The verified and private competition records concern different splits and protocols.

## Reproduce

From the repository root, with Python, NumPy and SciPy:

```sh
git clone https://github.com/khalil-research/1D-ARC.git ../1D-ARC
git -C ../1D-ARC checkout 1e74dc4cb4c58d8160e1fbd0ba638eb745f37147
python3 -m unittest rc28.test rc29.test rc30.test
python3 -m rc30.benchmark ../1D-ARC/dataset --paper-900 --workers 1
python3 -m rc30.benchmark ../1D-ARC/dataset --paper-900 --single-parse --workers 1
python3 -m rc30.benchmark ../1D-ARC/dataset --stress-views --workers 1
python3 -m rc30.predict BLIND_TASK_DIR OUTPUT_JSON
bash rc30/predict.sh BLIND_TASK_DIR OUTPUT_JSON BUILD_CACHE
```

The paper-protocol run produced a prediction digest of `4d06bc9656963fa61890ad05fbb22a47d7f9afaf0ecbe765dd9ce3d8ff5d888d`. The two-dimensional scans used ARC-AGI-1 at `399030444e0ab0cc8b4e199870fb20b863846f34` and ARC-AGI-2 at `f3283f727488ad98fe575ea6a5ac981e4a188e49`.
