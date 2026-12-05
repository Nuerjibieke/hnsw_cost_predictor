# Complete theoretical proofs

Supplement to **Geometry-Aware HNSW Search Cost Prediction**.

- [Read the complete proofs (PDF)](theoretical_proofs.pdf)
- [LaTeX source](theoretical_proofs.tex)

Complete proofs for Section IV-D, using the paper's numbering:

| Paper result | Proof |
| --- | --- |
| Lemma 1 | Pairwise inversion probability and expected inversion count |
| Lemma 2 | Bounds relating inversions to the total examination count |
| Theorem 3 | Relative Contrast Lower Bound |
| Theorem 4 | Separation Score Bounds |
| Lemma 5 | Nearby background vectors |
| Theorem 6 | Neighborhood Growth Lower Bound |

## Build

```bash
tectonic theoretical_proofs.tex
```

Or run `pdflatex theoretical_proofs.tex` twice. References are included in the source.
