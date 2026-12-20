# Results of protocol 5, 20.12.2026 (numbers: out/analysis5.txt, out/clust5_*.json)

Run on the frozen code (out/protocol5.sha). analyse5.py was written during the run, before the results were seen. The run took 3.4–4.8 h per chunk, mostly Leiden resolution bisection on weighted graphs.

Criteria (all three chunks needed):
- **P1 (nesting R > U): PASS**, 3/3: D 0.62→0.89, E 0.46→0.96, F 0.45→0.70.
- **P2 (R beats Jaccard and degree controls): FAIL**, 2/3. On E the degree correction G nests better than the flow (0.985 vs 0.958).
- **P3 (dendrogram purity at level 2, R beats U, J, G): FAIL**, 1/3; only F passes. On D, G is level with R (0.474 vs 0.465). On E the flow is worse than no weights (0.260 vs 0.318).

The nesting measure is flawed. Normalised entropy of level-2 cluster sizes is lower after every reweighting, and on E it collapses to 0.06–0.13 (U 0.66): there is one giant cluster plus small ones. Small clusters then sit inside the giant one trivially. This explains why nesting on E is near 1 while NMI at level 2 drops from 0.38 to 0.14. So the reweightings make clusters less even, not more, and the nesting gain is partly this artefact.

Descriptive:
- The degree correction 1/sqrt(deg u * deg v) behaves much like the flow: nesting within 0.05–0.09 of it, purity close or equal.
- Static curvature (one step) lies between U and R.
- NMI at level 3 is almost identical for all weightings.

Reading: the flow does change the hierarchy, but most of the effect comes from weakening edges at hubs. A simple degree correction gives the same. Only on chunk F (Order) is the flow better than every control on both measures.
