# Results of protocol 4, 19.12.2026 (numbers: out/analysis4.txt, out/clust_*.json)

Run on the frozen code (out/protocol4.sha). analyse4.py was written during the run, before any results were seen.

After hiding 10% of the arrows, chunk A fell apart. Its largest component keeps 7,186 of 10,663 vertices; 3,477 were dropped as the protocol says. B lost 443 vertices, C lost 380.

NMI at level 2, mean of 5 seeds (M1 Leiden; M2 Leiden after the flow; M3/M4 core and nebula on top of them; random ≈ 0.05–0.08):

| chunk | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| A | 0.704 | 0.707 | 0.689 | 0.691 |
| B | 0.722 | 0.751 | 0.699 | 0.702 |
| C | 0.726 | 0.732 | 0.714 | 0.722 |

Criteria (all three chunks needed):
- H1 (flow helps Leiden): passes on B and C; on A +0.004 ± 0.003, not significant. **FAIL** by the protocol, though positive in all three chunks.
- H2 (core and nebula improve the partition): worse in every chunk for both pairs. **FAIL**.
- H3 (overlapping clouds find premises better than Leiden): MRR M4_over − M1 is −0.048 / −0.047 / −0.033, intervals below zero. **FAIL**.

Descriptive:
- ARI at level 2 is much higher after the flow: M1 vs M2 0.32 vs 0.45 (A), 0.33 vs 0.60 (B), 0.33 vs 0.42 (C). Overlapping NMI agrees.
- Nesting, the share of level-3-count clusters lying ≥90% inside one level-2-count cluster: M1 0.59 / 0.67 / 0.72, M2 0.88 / 0.88 / 0.91. Flow clusters form a far more consistent hierarchy.
- A 10-step flow is worse than a 2-step one.
- At level 1 (3–4 classes) Leiden is unreliable (B: NMI 0.04).
- For premise search every clustering loses to flat personalized PageRank × ln(1+u) with no clusters (MRR 0.24–0.28 against 0.16–0.18). Flow clusters are worse than plain Leiden here.
- Overlaps cover 10–20% of vertices.
