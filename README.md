# RE_polyhedra_metrics

Python script that measures the coordination polyhedra around rare-earth atoms in crystal structures (CIF files).

> **Work in progress.** This is not a complete or maintained program. It is a research script, shared as it is.
> Check its results before you use them.

It was built as part of my undergraduate research in Dr. Anton Oliynyk's lab, Department of Chemistry, Hunter College
(City University of New York).

## What it does

For every rare-earth site (Y, La–Nd, Sm, Gd–Tm, Lu) in each CIF file, the script:

1. finds the neighboring atoms with [cifkit](https://pypi.org/project/cifkit/),
2. chooses the coordination number from the largest gap in the sorted neighbor distances,
3. builds the polyhedron as a convex hull and merges coplanar triangles into faces,
4. reports the polyhedron volume, the distance from the central atom to the average neighbor position, the distance to
   the nearest face center, the largest face area, and the number and shapes of the faces.

Columns ending in `_wo` repeat this with a second rule for the coordination number, which stops before the first neighbor
of the same element as the central atom.

## How to run it

```
pip install cifkit scikit-spatial scipy numpy pandas tqdm
python RE_polyhedra_metrics.py
```

Start it from this folder and choose a subfolder that contains `.cif` files. The results are written next to the script:

| File | Contents |
|---|---|
| `<folder>_RE_polyhedra_metrics.csv` | one row per rare-earth site |
| `<folder>_RE_polyhedra_summary.csv` | smallest and largest values per structure |
| `<folder>_RE_polyhedra_summary_wo.csv` | the same for the `_wo` columns |
| `<folder>_RE_polyhedra_errors.csv` | sites that failed, if any |

## Known limits

- The CSV files in this repository come from an earlier version of the script. Their columns, and some coordination
  numbers, differ from what the current version gives. Running the script on `CIF/` overwrites
  `CIF_RE_polyhedra_metrics.csv`.
- There are no automated tests.

## License

The code is released under the [MIT License](LICENSE). The license does not cover the files in `CIF/`: they were exported
from Pearson's Crystal Data and remain © ASM International and Material Phases Data System (MPDS) and National Institute
for Materials Science (NIMS), all rights reserved.
