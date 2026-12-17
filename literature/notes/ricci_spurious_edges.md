# Discrete Ricci curvature for spurious/adversarial edge detection, and Ricci curvature in RAG/GraphRAG/KG — novelty check for RicciGuard

Scope: RicciGuard = multiscale (random-walk time t) Ollivier–Ricci curvature (ORC) to rank false bridging edges injected into a GraphRAG KG and cut them (surgery), compared against Microsoft GraphRAG's hierarchical Leiden. Searches done 2026-12-17. Items marked UNVERIFIED could not be confirmed against a primary page.

## Q1. Multiscale/dynamical ORC (Gosztolai & Arnaudon 2021) and follow-ups: has anyone used it to separate true vs false bridges or for adversarial robustness?

### Takeaway
The multiscale ORC paper exists and frames curvature gaps over diffusion time as signatures of bottleneck (bridge) edges and communities. I found no work that uses multiscale/dynamical ORC specifically to tell *false* (injected) bridges from *true* ones, or for adversarial/poisoning robustness. That is the clearest open niche for RicciGuard.

### Cited Findings
- Gosztolai A., Arnaudon A., "Unfolding the multiscale structure of networks with dynamical Ollivier-Ricci curvature", Nature Communications 12 (2021), DOI 10.1038/s41467-021-24884-1, arXiv 2106.05847. Edge curvature is defined by comparing diffusion processes started at the two endpoints; as diffusion time grows, the curvature distribution shows gaps at characteristic timescales that mark bottleneck edges limiting information spread. These gaps reflect communities down to the detectability phase transition. The paper also builds a geometric modularity for multiscale community detection — [arXiv](https://arxiv.org/pdf/2106.05847); [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8316456/)
- Motivation: classical ORC is local and depends on endpoint degrees; the dynamical version removes that dependence. The paper reports that the static Ricci-flow method of Ni et al. failed to cluster one of its test graphs for any value of its parameter — [arXiv HTML](https://arxiv.org/html/2106.05847.pdf)
- A 2025 survey on graph cores cites Gosztolai & Arnaudon as using diffusion-generated measures across scales and covers extensions to hypergraphs/simplicial complexes. It names no adversarial or false-edge application — [arXiv 2506.19857](https://arxiv.org/pdf/2506.19857)
- The closest recent "curvature-driven denoising" preprint is Fang Y., Ren C.-X., "Network Denoising Revisited: A Ricci-Flow-Inspired Graph Diffusion Method", arXiv 2608.16923 (Aug 2026, cs.SI/cs.LG). It uses relative edge curvature to modulate a diffusion kernel and update edge weights so that a noisy network converges to a denoised one. Negatively curved edges tend to be suppressed. The abstract does not name the curvature type or an explicit multiscale time parameter, and it addresses generic measurement noise, not adversarial or injected bridges — [arXiv abs](https://arxiv.org/abs/2608.16923)

### Inferences
- The step "scan diffusion time t, find where injected bridges separate from genuine inter-community bridges" is not reported in anything found. Gosztolai & Arnaudon treat all bottleneck edges as structure, not as noise.
- Ricci-Diffusion (2608.16923) is the nearest denoising competitor and should be cited and ideally compared against. Its abstract lacks a multiscale t-scan and adversarial framing.

### Gaps
- I did not read the full text of 2608.16923 (curvature type, baselines, whether it injects false edges).
- No direct follow-up by Gosztolai/Arnaudon on robustness was found. A citation-graph check (Semantic Scholar, "cited by") was not done.

## Q2. Curvature for adversarial robustness of GNNs, rewiring/oversquashing, and pruning spurious kNN edges

### Takeaway
"Negative ORC means adversarial/shortcut edge" is already established in at least three lines: Cure-GNN (adversarial edges in GNNs), Ricci-GNN (Ricci-flow geometry against structural poisoning) and ORC-ManL (ICLR 2025, pruning shortcut edges in kNN graphs, with theory). RicciGuard cannot claim the basic idea of curvature-based spurious-edge removal. It can claim only the multiscale t-dimension, the KG/GraphRAG setting and the comparison with Leiden.

### Cited Findings
- Cure-GNN: Xiao Y., Xing Z., Liu A.X., Bai L., Pei Q., Yao L., "Cure-GNN: A Robust Curvature-Enhanced Graph Neural Network Against Adversarial Attacks", IEEE TDSC 20(5):4214–4229, DOI 10.1109/TDSC.2022.3211955. It uses graph Ricci curvature to separate adversarial edges from normal ones, capturing direct and indirect (multi-hop) links, and merges curvature into node features through residual learning. It is evaluated on node classification — [Crossref](https://api.crossref.org/works/10.1109%2FTDSC.2022.3211955); [Unpaywall](https://unpaywall.org/10.1109%2FTDSC.2022.3211955)
- Ricci-GNN, "Ricci-GNN: Defending Against Structural Attacks Through a Geometric Approach". It builds a geometric representation of the graph with Ricci flow that is claimed to be stable under edge tampering, trains GNNs on graphs resampled from it, and claims SOTA against several poisoning attacks. Title and abstract were seen on a PapersWithCode mirror. arXiv ID, authors and venue are UNVERIFIED (the arXiv search returned nothing, and the PapersWithCode page now redirects) — [PapersWithCode mirror](https://astro.paperswithcode.com/paper/ricci-gnn-defending-against-structural)
- Topping J., Di Giovanni F., Chamberlain B.P., Dong X., Bronstein M.M., "Understanding over-squashing and bottlenecks on graphs via curvature", ICLR 2022 (honourable mention), arXiv 2111.14522. It introduces Balanced Forman curvature, a lower bound to ORC, proves that negatively curved edges cause over-squashing bottlenecks, and proposes Stochastic Discrete Ricci Flow rewiring. Rewiring adds support around negative edges rather than deleting them as spurious — [arXiv](https://arxiv.org/abs/2111.14522v3); [ICLR](https://iclr.cc/virtual/2022/oral/6850)
- Fesser L., Weber M., "Mitigating Over-Smoothing and Over-Squashing using Augmentations of Forman-Ricci Curvature", arXiv 2309.09384 (LoG 2023 as far as I recall, venue not verified here). It proposes linear-time AFRC-based rewiring with a heuristic for picking hyperparameters — [arXiv](https://arxiv.org/pdf/2309.09384)
- Nguyen et al., "Revisiting Over-smoothing and Over-squashing Using Ollivier-Ricci Curvature", ICML 2023 (PMLR v202). It links over-smoothing to positive curvature and over-squashing to negative curvature — [PMLR](https://proceedings.mlr.press/v202/nguyen23c.html)
- Critical replication: "The Effectiveness of Curvature-Based Rewiring and the Role of Hyperparameters in GNNs Revisited", arXiv 2407.09381. It reports that the gains depend strongly on hyperparameters. This is a relevant caution for any curvature-threshold method — [arXiv](https://arxiv.org/pdf/2407.09381)
- ORC-ManL: Saidi T.L., Hickok A., Blumberg A.J., "Recovering Manifold Structure Using Ollivier-Ricci Curvature", ICLR 2025, arXiv 2410.01149. Shortcut edges in noisy kNN graphs have more negative ORC than manifold-following edges. Candidates with extremely negative ORC are pruned unless an estimated-metric-distortion check says they are short. Theory is given for manifold recovery, and the method beats other pruning approaches on downstream tasks (including scRNA-seq). Earlier work cited there (Zhan et al. 2009, Elhenawy et al. 2019) already pruned very-negative-ORC edges, justified through community detection — [arXiv](https://arxiv.org/pdf/2410.01149); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/38181d6ee614ee613d26df31281a6847-Abstract-Conference.html)
- Counter-view: JORC-UMAP, arXiv 2601.16552 (2026), argues that removing negative-curvature edges can break global connectivity because they often are key structural pathways. It reinforces those edges instead — [arXiv](https://arxiv.org/pdf/2601.16552)
- Curvature of neural-network graphs vs adversarial robustness (correlational, not input graphs): arXiv 2410.19607 reports that adversarially trained models have fewer negative-curvature edges — [arXiv](https://arxiv.org/pdf/2410.19607)
- Cost: "Efficient Curvature-aware Graph Network", arXiv 2511.01443, calls ORC prohibitively expensive at scale and proposes effective-resistance curvature as a substitute — [arXiv](https://arxiv.org/pdf/2511.01443)

### Inferences
- The core reviewer objection RicciGuard must pre-empt is: "this is ORC-ManL/Cure-GNN applied to a KG". The answer has to be the multiscale t (single-step ORC cannot tell a true inter-community bridge from an injected one, both being negative) and the KG/GraphRAG evaluation.
- JORC-UMAP's critique matters here. True bridges in a KG are also negatively curved, so naive negative-ORC cutting will remove real cross-topic links. The multiscale argument has to be demonstrated empirically: false bridges and true bridges should separate at some t.

### Gaps
- Ricci-GNN bibliographic details are unverified.
- Full texts of Cure-GNN and Ricci-GNN were not read: the exact curvature type (ORC vs. other), attacks used (Metattack/Nettack) and baselines are unknown.

## Q3. Ricci curvature in knowledge graphs, RAG, GraphRAG

### Takeaway
There is one RAG paper (Ricci-Filtration, a chunk reranker, not a KG) and one KG-embedding paper (RicciKGE, which lists curvature-guided pruning of suspicious triples only as future work). I found no paper that uses Ricci curvature on a GraphRAG entity graph, for KG error detection, or against Leiden communities. On published evidence RicciGuard's specific combination looks novel, but the field is moving fast (2026 preprints).

### Cited Findings
- Qin T., Huang W.-M., "Ricci-Filtration: Boosting Retrieval-Augmented Generation Reranker to Query-Answer Tasks by Discrete Ricci Flow", arXiv 2606.15482 (13 Jun 2026, stat.ML/cs.LG). The query and retrieved chunks form a graph with embedding-similarity edges. Normalized discrete Ricci flow scores each chunk's structural importance, and chunks with large weights and negative curvature relative to the query node are filtered before the reranker. It reports gains in accuracy/precision/recall/F1 over reranking baselines. The abstract names no KG or GraphRAG, no multiscale time, and no curvature type. The cost of iterative curvature over the whole corpus is noted as prohibitive — [arXiv abs](https://arxiv.org/abs/2606.15482); [HTML](https://arxiv.org/html/2606.15482)
- RicciKGE, "Local-Curvature-Aware Knowledge Graph Embedding: An Extended Ricci Flow Approach", arXiv 2512.07332 (Dec 2025). It couples KGE gradients with discrete Ricci curvature through an extended Ricci flow. It states that spurious links can show anomalous curvature and suggests, as future work, curvature-guided rewiring that prunes suspicious triples — not implemented — [arXiv](https://arxiv.org/pdf/2512.07332)
- WaxGraph (GitHub, a tool, not research): a Markdown/Obsidian KG tool that uses ORC via log-domain Sinkhorn to separate redundant clusters from cross-domain bridges. It is evidence that practitioners already apply ORC to personal KGs — [GitHub](https://github.com/61321001/waxgraph)
- Related curvature-in-graph-learning: Curvature Graph GAN (WWW 2022, arXiv 2203.01604) — [arXiv](https://arxiv.org/pdf/2203.01604)
- GraphRAG robustness context (no curvature):
  - "GraphRAG under Fire", arXiv 2501.14050: graph indexing makes GraphRAG more robust to simple poisoning but opens new attack surfaces. Its GragPoison attack targets many queries at once — [arXiv](https://arxiv.org/html/2501.14050v2)
  - LogicPoison (ACL 2026 long, arXiv 2604.02954) notes that naive poisoning is topologically marginalized because synthetic entities fail to integrate into coherent Leiden communities. It attacks through entity swaps that redirect reasoning paths and bypass GraphRAG's community summarization and filtering — [ACL Anthology](https://aclanthology.org/2026.acl-long.252/); [arXiv](https://arxiv.org/abs/2604.02954)
  - KEPo, arXiv 2603.11501: conventional RAG poisoning yields isolated subgraphs. KEPo forges knowledge-evolution paths that link poisoned content into genuine communities, which is effectively the creation of false bridges — [arXiv](https://arxiv.org/pdf/2603.11501)
  - BadGraph (USENIX Security 2026): a structure-based availability attack that exploits Leiden community detection, degree sorting and PPR in GraphRAG — [USENIX PDF](https://www.usenix.org/system/files/usenixsecurity26-yan-leiming.pdf)
  - "Characterizing the blast radius of triple level poisoning attacks in KG-RAG systems" (Discover AI, Springer, 2026): with GraphRAG default resolution, Leiden produced about 144 communities on a 50-abstract biomedical corpus. Hub entities (p53) sit in several communities, so one poisoned hub corrupts community-level context for many queries. The "14 queries per injected fact" figure comes only from a news write-up and is UNVERIFIED — [Springer](https://link.springer.com/article/10.1007/s44163-026-02733-8)

### Inferences
- KEPo and LogicPoison give RicciGuard a ready threat model: attacks deliberately create bridges into genuine communities to avoid topological marginalization. A curvature-based bridge detector is a natural, unpublished defense against exactly that. Citing KEPo/LogicPoison would strengthen the motivation.
- "Compared against hierarchical Leiden" needs care. Leiden is a partitioner, not an edge-ranking defense. The fair framing is: does Leiden's partition/summary degrade under injected bridges, and does curvature surgery before Leiden restore it? Edge-level detection should also be compared with edge-level baselines (Q4).

### Gaps
- I did not search Chinese venues or 2026 workshop papers exhaustively. A Ricci+GraphRAG preprint from Nov–Dec 2026 could exist that the search engine did not surface.
- Ricci-Filtration's full text (curvature type, datasets) was not read.

## Q4. KG error-detection literature and structural baselines (edge betweenness, Jaccard/common neighbours, link prediction)

### Takeaway
KG error detection is a mature field (KGTtm, CKRL, CAGED, path-ranking-guided embeddings), mostly built on embeddings and paths. Purely structural baselines (Jaccard/common neighbours, edge betweenness) are standard in GNN-defense work, and Jaccard preprocessing alone recovers a large share of the attacked accuracy. RicciGuard must beat these cheap baselines, or show complementarity, to be credible.

### Cited Findings
- Surveys:
  - Xue & Zou, "Knowledge Graph Quality Management: A Comprehensive Survey" (IEEE TKDE). It covers assessment → error detection → correction → completion — [PDF](https://www.wict.pku.edu.cn/docs/20240422164533167415.pdf)
  - A 2025 task-oriented KG reasoning survey splits error detection into rule-based and KGE-based models — [arXiv 2506.11012](https://arxiv.org/pdf/2506.11012)
- KGTtm / TTMF (arXiv 1809.09414): a triple-trustworthiness score that uses a PageRank-like resource allocation over the graph structure. It is evaluated on Freebase error detection — [arXiv](https://arxiv.org/pdf/1809.09414)
- CAGED, "Contrastive Knowledge Graph Error Detection" (CIKM 2022, arXiv 2211.10030): triples become nodes of a hypergraph and are scored by contrastive KGE. It is the common SOTA reference point — [arXiv](https://arxiv.org/pdf/2211.10030)
- "Guiding Graph Embeddings using Path-Ranking Methods for Error Detection in Noisy KGs" (arXiv 2002.08762): path-ranking structural scores guide embeddings — [arXiv](https://arxiv.org/pdf/2002.08762)
- SCEF (arXiv 1902.06377): support–confidence-aware embedding for KG refinement. Higher model score means more likely noise — [arXiv](https://arxiv.org/pdf/1902.06377)
- CrossVal (arXiv 2008.06995): cross-graph representation learning for triple validation — [arXiv](https://arxiv.org/pdf/2008.06995)
- Structural/similarity baselines from GNN defense:
  - GCN-Jaccard (Wu et al., IJCAI 2019) prunes edges between nodes with low feature-Jaccard similarity, because attacks mostly add edges between dissimilar nodes.
  - GNNGuard (Zhang & Zitnik, NeurIPS 2020, arXiv 2006.08149) re-weights and prunes by cosine similarity of representations at every layer. In GNNGuard's own Nettack table, GCN on Cora scored 0.826 clean, 0.250 attacked, 0.525 with GNN-Jaccard and 0.705 with GNNGuard — [arXiv](https://arxiv.org/pdf/2006.08149)
  - A 2026 benchmark paper re-evaluates these defenses: [arXiv 2605.05534](https://arxiv.org/pdf/2605.05534)

### Inferences
- In a GraphRAG KG without node features, the analogue of Jaccard is the neighbourhood Jaccard/common-neighbour count (or Adamic–Adar). Injected bridges between unrelated communities will typically have zero common neighbours, so this baseline may already be very strong. Edge betweenness (Girvan–Newman) targets exactly inter-community edges and is the natural non-curvature baseline. Note that ORC at t=1 correlates strongly with neighbourhood overlap (triangles/common neighbours), so RicciGuard must show gains specifically from t>1.
- Recommended baseline set: Jaccard/CN/Adamic–Adar, edge betweenness, a link-prediction score (e.g., a KGE plausibility score from TransE/RotatE, i.e. the KG-error-detection standard), single-scale ORC (Ni et al.), Forman/AFRC (cheap), and Lower Ricci Curvature (Q5).

### Gaps
- I found no published head-to-head of curvature vs. edge betweenness vs. Jaccard on KG error detection. This is a gap RicciGuard could fill, but it also means there is no prior number to cite.
- The Wu et al. 2019 IJCAI paper itself was not fetched (seen only via secondary descriptions).

## Q5. Ricci-flow community detection and fast/approximate variants

### Takeaway
Ricci-flow community detection with surgery (cutting heavy inter-community edges) is established (Ni et al. 2019). Normalized flows (Lai–Bai–Lin 2022), linear-time Lower Ricci Curvature (Park & Li, TMLR 2025, with GMM-threshold edge removal) and an LRC→ORC sparsification pipeline (arXiv 2610.38708, Oct 2026) already exist. The "surgery" in RicciGuard is therefore not new as a mechanism. Its novelty must lie in what is cut (injected false bridges vs. genuine ones) and in the multiscale criterion.

### Cited Findings
- Ni C.-C., Lin Y.-Y., Luo F., Gao J., "Community Detection on Networks with Ricci Flow", Scientific Reports 9 (2019), DOI 10.1038/s41598-019-46380-9, arXiv 1907.03993. Under ORC-based discrete Ricci flow, intra-community edges shrink and inter-community edges stretch, and surgery then removes the stretched edges. An author correction added the code link (GraphRicciCurvature) — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6620345/); [correction](https://www.nature.com/articles/s41598-019-49491-5)
- Lai X., Bai S., Lin Y., "Normalized discrete Ricci flow used in community detection", Physica A 597 (2022) 127251. It is a normalized flow based on Lin–Lu–Yau curvature that preserves the total edge weight — [ADS](https://ui.adsabs.harvard.edu/abs/2022PhyA..59727251L/abstract)
- Later theory on such flows: piecewise-linear Ricci flows (arXiv 2505.15395, SIAM), core detection via Ricci flows (arXiv 2508.01400), a modified Ricci flow on weighted graphs (arXiv 2408.09435) — [arXiv 2505.15395](https://arxiv.org/pdf/2505.15395); [arXiv 2508.01400](https://arxiv.org/html/2508.01400v2)
- Park Y., Li Y., "Lower Ricci Curvature for Efficient Community Detection", TMLR 2025, arXiv 2401.10124. LRC is a linear-time lower bound related to ORC with Cheeger/diameter bounds. Preprocessing removes edges whose LRC is below a GMM-derived threshold — [arXiv](https://arxiv.org/pdf/2401.10124); [TMLR listing](https://mlanthology.org/tmlr/2025/park2025tmlr-lower/); [code](https://github.com/parkyunjin/LowerRicciCurv)
- Kolahdooz A., Garcia J.J., Percival S., "Curvature-Guided Sparsification for Graphs with Community Structure", arXiv 2610.38708 (28 Oct 2026, cs.SI). It uses LRC filtering followed by ORC and Ricci flow on the reduced graph, and compares with ORC-only sparsification by ARI/NMI. The abstract does not mention noisy/spurious edges, multiscale time, or betweenness/Jaccard baselines — [arXiv abs](https://arxiv.org/abs/2610.38708)
- Sinkhorn (entropic OT) approximation of ORC is used in practice (e.g., the WaxGraph tool, and optionally in the GraphRicciCurvature library). I did not verify a dedicated paper here — [GitHub WaxGraph](https://github.com/61321001/waxgraph)

### Inferences
- The likely closest prior art overall, ranked for a reviewer:
  1. Gosztolai & Arnaudon 2021 (multiscale ORC, bottleneck edges over t).
  2. ORC-ManL ICLR 2025 (negative ORC for spurious shortcut edges, with a second check to spare genuine short edges, conceptually identical to "false vs true bridge").
  3. Cure-GNN / Ricci-GNN (curvature against adversarial edges).
  4. Ni et al. 2019 / Park & Li 2025 (curvature surgery before community detection).
  5. Ricci-Filtration 2026 (curvature in RAG) and RicciKGE (curvature-pruning of KG triples proposed as future work).
- Novelty that survives:
  - multiscale t applied to distinguish injected vs genuine bridges;
  - the GraphRAG entity-graph setting under realistic poisoning (KEPo/LogicPoison-style bridges);
  - pre-Leiden surgery evaluated by downstream GraphRAG community/answer quality.
  - Each piece is incremental, but the combination is not found in the literature.
- Leiden itself may already partly marginalize injected entities (LogicPoison's observation), so the experiment must use attacks that create bridges into genuine communities. Otherwise the baseline wins trivially.

### Gaps
- No verified multiscale-ORC false-edge paper was found, but the absence is from search-engine coverage, not a systematic citation-graph review.
- 2610.38708's full results (whether LRC filtering removes noise edges) were not read.
