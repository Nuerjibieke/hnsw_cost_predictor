# Complete theoretical proofs

Supplement to **Geometry-Aware HNSW Search Cost Prediction**.

- [Read the complete proofs (PDF)](theoretical_proofs.pdf)
- [LaTeX source](theoretical_proofs.tex)

The document expands the proofs in Section IV-D. Lemma and theorem numbers,
assumptions, and bounds match the paper:

| Paper result | Proof |
| --- | --- |
| Lemma 1 | Pairwise inversion probability and expected inversion count |
| Lemma 2 | Bounds relating inversions to the total examination count |
| Theorem 3 | Relative Contrast Lower Bound |
| Theorem 4 | Separation Score Bounds |
| Lemma 5 | Nearby background vectors |
| Theorem 6 | Neighborhood Growth Lower Bound |

The proofs include the Gaussian difference calculation, the counting argument,
the convexity and Jensen steps, cancellation of linear terms, both Taylor
remainder limits, the definitions of the comparison constants, and the
conditional probability and two expectations used in Theorem 6. The final
discussion states the conditions connecting the LID estimate to the exponent.

## Build

With Tectonic:

```bash
tectonic theoretical_proofs.tex
```

Alternatively, run `pdflatex theoretical_proofs.tex` twice. References are
included in the source, so no separate bibliography file is required.
