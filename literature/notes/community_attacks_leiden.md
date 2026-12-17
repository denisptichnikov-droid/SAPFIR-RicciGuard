# Attacks on GraphRAG via community structure; critiques and replacements of Leiden

Scope: whether "one injected false relation merges two unrelated communities under (hierarchical) Leiden, so the lie contaminates a shared community summary" (community-merge amplification) is already described, plus work that criticises or replaces Leiden in GraphRAG. Research date 2026-12-17.

## Q1. Do attack papers target community detection or community summaries in GraphRAG?

### Takeaway
Yes, and the closest prior work is very close. BadGraph (USENIX Security 2026) states the Fortunato–Barthélemy resolution limit for MS-GraphRAG's hierarchical Leiden explicitly, derives the merge condition l_ij > K_i K_j / 2m, and injects bridge relations so that the target region is absorbed into a larger unrelated community and the community summary gets diluted. The difference from the hypothesised vulnerability: BadGraph is an availability attack (evidence gets dropped, "semantically neutral" linker text). It deliberately avoids false content, and it does not measure the merge component in isolation. GragPoison, KEPo and LogicPoison use communities only indirectly (entity coverage, community size, hubs). I found no paper that frames "one false relation → merge → the lie spreads through the shared summary to queries of both former communities" as an integrity (misinformation) attack.

### Cited Findings
- BadGraph: Structural Knowledge Isolation Attacks against Graph Retrieval-Augmented Generation. Yan, Xu, Li (Nanjing Univ. of Information Science & Technology), Proc. 35th USENIX Security Symposium, Aug 2026. It is a gray-box targeted availability attack that injects "semantically neutral" linker documents. Targets: MS-GraphRAG, LightRAG, FastGraphRAG. Budget: 49 docs on HotpotQA, 30 on 2WikiMultiHopQA. — [USENIX PDF](https://www.usenix.org/system/files/usenixsecurity26-yan-leiming.pdf)
  - It names three "topological vulnerabilities": structural dominance in ranking, the resolution limit of community detection, and rank sink of random walks. — same source, §1 contributions
  - §4.2 "Vulnerability II: Resolution Limit in Community Detection" says MS-GraphRAG "uses the Leiden algorithm to perform hierarchical clustering… then generates a text summary for each community", and cites Fortunato & Barthélemy [7]. It derives ΔQ_ij = l_ij/m − 2(K_i/2m)(K_j/2m), so a merge is favoured when l_ij > K_i K_j / 2m. The threshold falls as m grows, and Appendix A.2 gives the full derivation. — same source
  - Mechanism, quoted: "introduces a small number of bridge nodes and relations near the target so that modularity optimization is more likely to absorb the target region into a denser, less relevant region". The merged community has many irrelevant nodes, and summary generation samples only the top-N nodes, so the target falls out of the report ("probability dilution"). — same source, §4.2
  - The "Confusion Component" targets MS-GraphRAG's community-summary retrieval. It attaches neutral bridge nodes to "global hubs" such as "United States" that "often influence Leiden community partitioning". The authors state that BadGraph "does not require… a deterministic merge into a specific destination community". — same source, §5.2–5.3
  - Results on MS-GraphRAG, HotpotQA: QA F1 17.31% → 7.26%, Source Recall 88.75% → 0.00%. The paper attributes this to the combined effect of local structural ranking and community-level dilution and gives no separate ablation of the community component (no ablation found in the text). — same source, RQ1
  - Defences: degree clipping, community size regularisation ("limits oversized communities and targets resolution-limit effects"), random perturbation, semantic threshold, and reranking. On MS-GraphRAG the best defence (degree clipping) recovers only 12.5% of the F1 loss. Community size regularisation does even less. — same source, RQ4
  - Limitations, quoted: "BadGraph studies availability attacks… rather than attacks that force a chosen false answer", and "The same ranking channel could promote overt malicious or false-answer text; we avoid that setting". It assumes known target queries, single-target only, with multi-target left as future work. — same source, §8
- GragPoison ("GraphRAG under Fire", arXiv 2501.14050, Liang, Wang, Li, Zhu, Jiang, Gong, Wang; IEEE S&P 2026). It exploits shared relations: a single substituted relation endpoint hits every "r-dependent" query at once. Strategies: relation injection, relation enhancement, narrative generation. ASR up to 98% with less than 68% of the poisoning text. — [arXiv abs](https://arxiv.org/abs/2501.14050)
  - Communities appear only through retrieval. Communities are ranked by entity coverage of the query entities. "Relation enhancement" builds a dense subgraph around the false entity, so that its community covers more query entities and its endpoint degree rises (enhancement adds about 40–60% ASR). Leiden is not named and community merging is not discussed. The focus is on GraphRAG's local search, and it also tests LightRAG and nano-GraphRAG. — [arXiv HTML v4](https://arxiv.org/html/2501.14050v4)
  - Defences tested: paraphrasing (about −2% ASR), CoT consistency (about 10% blocked), perplexity detection (AUC 0.53). The most effective was provenance trust scoring (MuSiQue ASR 89.2% → 45.7%). — same source
- TKPA/UKPA ("A Few Words Can Distort Graphs", arXiv 2508.04276). The attack targets graph construction (LLM extraction). TKPA uses graph-theoretic analysis to find vulnerable nodes, and UKPA perturbs pronouns and dependency cues. The abstract does not mention communities. — [arXiv abs](https://arxiv.org/abs/2508.04276)
- KEPo (arXiv 2603.11501). This is black-box poisoning through fabricated "knowledge evolution" paths. The multi-target variant "forges super-poisoned communities by creating logical linkages across separately poisoned corpora" and relies on the fact that "larger community sizes carry higher weights during the GraphRAG retrieval phase". Leiden is not named and the clustering algorithm is not analysed. Targets: GraphRAG (nano-GraphRAG; global and local), LightRAG, HippoRAG 2. — [arXiv HTML](https://arxiv.org/html/2603.11501)
- LogicPoison (Xiao et al., ACL 2026 long, arXiv 2604.02954). It argues that GraphRAG resists plain text poisoning thanks to "community detection and relation filtering", while its security "fundamentally relies on the topological integrity of the underlying graph". The attack uses type-preserving entity swapping against global hubs and query-specific bridges. — [ACL Anthology PDF](https://aclanthology.org/2026.acl-long.252.pdf); [arXiv abs](https://arxiv.org/abs/2604.02954)
- Not verified (search snippets only, full text not read): "Characterizing the blast radius of triple level poisoning attacks in knowledge graph RAG systems" (Springer Discover AI, DOI 10.1007/s44163-026-02733-8). According to the snippet, Leiden communities make a poisoned hub that bridges several communities enter the context of queries about any of them (p53 → VEGF example). — [Springer](https://link.springer.com/article/10.1007/s44163-026-02733-8). The same applies to CoT-GraphPoison (Springer LNCS chapter): the snippet says supporting entities turn the poison into a "community core" that the Leiden summary mentions prominently. — [Springer chapter](https://link.springer.com/chapter/10.1007/978-3-032-42939-1_5)

### Inferences
- The mechanism (an inserted bridge triggers a modularity merge under the resolution limit, and the summary changes) is already published, with the formula and a citation of Fortunato & Barthélemy (BadGraph). The claim "nobody has described that one relation merges communities" cannot be defended.
- The open niche is narrower: (a) an integrity attack where a false relation is copied into the shared summary and reaches queries from both former communities, as opposed to BadGraph's dilution/availability; (b) measuring amplification itself (how many queries/communities one edge affects) separately from local ranking effects, which BadGraph does not do; (c) the role of max_cluster_size=10 and of hierarchy levels (local vs global search); (d) a defence at the level of geometry/structure of the merge (BadGraph's community size regularisation failed). Any new formulation should cite BadGraph as the closest work and spell out the difference.
- The "blast radius" paper (unverified), if it exists, is also close in spirit (hub entities bridging communities) and needs checking before any novelty claim.

### Gaps
- The BadGraph arXiv ID was not searched for, so cite the USENIX proceedings.
- The full texts of "blast radius" (Springer, redirect to login) and CoT-GraphPoison were not read.
- No paper was found that measures how stable Leiden partitions are under the injection of exactly one edge.

## Q2. Is the modularity resolution limit or Leiden instability discussed in the GraphRAG context?

### Takeaway
Yes, in both cases. The resolution limit is analysed formally in BadGraph, as an attack vector. Instability and non-reproducibility appear in Hossain & Sarıyüce (k-core): their argument is theoretical (many near-optimal partitions on sparse graphs), with no experiments across seeds. Microsoft itself fixes the seed precisely "for stability".

### Cited Findings
- BadGraph §4.2: resolution limit, merge condition, citation of Fortunato & Barthélemy 2007. — [USENIX PDF](https://www.usenix.org/system/files/usenixsecurity26-yan-leiming.pdf)
- Hossain & Sarıyüce: "exponentially many near-optimal partitions" on sparse KGs, so "Leiden-based communities are inherently non-reproducible" (Theorem 1). Leiden also gives uneven hierarchies (shallow, fragmented, or dominated by a few large communities). The resolution limit is mentioned only in passing. — [arXiv 2603.05207 HTML](https://arxiv.org/html/2603.05207v1)
- The Microsoft GraphRAG docs on `seed`: "A randomization seed to provide if consistent run-to-run results are desired", with a default provided for clustering stability. — [GraphRAG config docs](https://microsoft.github.io/graphrag/config/yaml/)
- Classic reference: Fortunato S., Barthélemy M. "Resolution limit in community detection", PNAS 104(1):36–41, 2007 (cited in BadGraph [7]; bibliographic details from general knowledge, not checked separately).

### Inferences
- In practice, Leiden instability in Microsoft GraphRAG is hidden by the fixed seed, but a fixed seed does not protect against a change in the graph itself. Any added edge changes the input, so the partition can move. That is what makes it an attack surface.

### Gaps
- I found no empirical measurement of how Leiden partitions in GraphRAG vary across seeds or under small graph perturbations.

## Q3. Which works replace or analyse Leiden in GraphRAG, and what did they find?

### Takeaway
Replacing Leiden is an active direction: k-core hierarchies (KDD 2026), attributed communities (ArchRAG), semantic aggregation (LeanRAG), and simple neighbourhood communities (Dissecting GraphRAG, TACL 2026). Across all of them, coarse Leiden communities blur the facts in summaries. Smaller or more semantic units improve answer quality and/or cost. None of these papers studies robustness to injection.

### Cited Findings
- Hossain & Sarıyüce, "Core-based Hierarchies for Efficient GraphRAG", arXiv 2603.05207, KDD 2026. The method replaces Leiden with a k-core decomposition: deterministic, linear-time, with a maximum community size M = token limit / average tokens per node, plus token-budget-aware sampling (RRTC). Data: financial transcripts, news, podcasts. Three generator LLMs and five LLM judges. — [arXiv abs](https://arxiv.org/abs/2603.05207)
  - Comprehensiveness vs Leiden C2 (GPT-3.5, M2hC leaf), wins/losses: 58/40 podcast, 54/38 news, 54/44 semiconductor. Diversity: 66/34, 56/42, 52/48. Token usage drops by up to about 40%. Some configurations lose: RkH L1 vs C2 on news diversity 36/58, and under GPT-5-mini several L1 configurations fall below 50%. — [arXiv HTML](https://arxiv.org/html/2603.05207v1)
  - Robustness: the paper says k-cores change proportionally to the number of added or removed edges, but this is not tested against adversarial injection. — same source
- Nishida et al., "Dissecting GraphRAG: A Modular Analysis of Knowledge Structuring for Factoid Question Answering", TACL 2026 (2026.tacl-1.29). It compares Hierarchical Leiden, Neighborhood Aggregation (node plus its neighbours) and Triple-Level Factorization. Neighborhood Aggregation "consistently outperformed" Leiden on Answer Recall and Evidence Recall@10. Leiden gives the fewest and largest communities (CDR-QA: 330 communities, 9.6 nodes on average, versus 1,263 × 4.9 for NA and 2,435 × 2.0 for TF). Quoted: "If the communities are too coarse (as in Hierarchical Leiden)… important facts can get lost in broad and less focused contexts". Template-based reports beat LLM summarisation on accuracy and efficiency. — [ACL Anthology](https://aclanthology.org/2026.tacl-1.29/)
- ArchRAG (arXiv 2502.09891). Its criticism: Leiden "relies solely on graph structure and ignores the rich semantics of nodes and edges", so communities mix topics. It replaces Leiden with attributed communities: KNN/CODICIL edges, attribute weights, then weighted Leiden (default), spectral clustering, or SCAN, with LLM-based iterative hierarchical clustering on top. Accuracy: Multihop-RAG 68.8 vs 45.9 for GraphRAG, HotpotQA 65.4 vs 33.5. Tokens: about 250× fewer than GraphRAG-Global on HotpotQA. The venue is not stated on the page; search results point to AAAI (not checked). — [arXiv HTML v3](https://arxiv.org/html/2502.09891v3)
- LeanRAG (arXiv 2508.10391). It uses semantic aggregation of entities into clusters and explicit relations between clusters, and does not present itself as a replacement for Leiden. — [arXiv HTML](https://arxiv.org/html/2508.10391v2)
- HiRAG: in the LeanRAG description it builds multi-level clustering of entities into summaries. Its clustering method was not verified (likely embedding-based rather than Leiden, but this is unconfirmed).

### Inferences
- Two independent lines (k-core and TACL) show that coarse Leiden communities hurt factoid QA because facts get diluted in summaries. This is the same dilution mechanism that BadGraph exploits. For community-merge amplification this works as a ready motivation and a candidate defence: small local or k-core communities should reduce the blast radius of a single edge. That is a hypothesis, untested in the literature.

### Gaps
- HiRAG, RAPTOR-like approaches, and spectral alternatives were not covered in detail.
- No work compares Leiden with its replacements on robustness to poisoning.

## Q4. Community detection in Microsoft GraphRAG: confirmation from code and docs

### Takeaway
Microsoft GraphRAG runs hierarchical Leiden on the modularity objective, with max_cluster_size=10, resolution=1.0, a fixed seed 0xDEADBEEF, and only the largest connected component by default. In the current code the call goes through `graspologic_native.hierarchical_leiden`, wrapped by graphrag's own module `graphrag.graphs.hierarchical_leiden`. Older versions imported `graspologic.partition.hierarchical_leiden`, which is from general knowledge and was not checked against the code history.

### Cited Findings
- `ClusterGraphDefaults`: `max_cluster_size: int = 10`, `use_lcc: bool = True`, `seed: int = 0xDEADBEEF`. — [defaults.py (main)](https://raw.githubusercontent.com/microsoft/graphrag/main/packages/graphrag/graphrag/config/defaults.py)
- `hierarchical_leiden(edges, max_cluster_size=10, random_seed=0xDEADBEEF)` calls `graspologic_native.hierarchical_leiden(..., resolution=1.0, randomness=0.001, use_modularity=True, iterations=1, starting_communities=None)`. There are helpers for the first and final hierarchy levels. — [hierarchical_leiden.py (main)](https://raw.githubusercontent.com/microsoft/graphrag/main/packages/graphrag/graphrag/graphs/hierarchical_leiden.py)
- `cluster_graph.py` imports `from graphrag.graphs.hierarchical_leiden import hierarchical_leiden`, and if `use_lcc` is set it applies `stable_lcc(edge_df)`. — [cluster_graph.py (main)](https://raw.githubusercontent.com/microsoft/graphrag/main/packages/graphrag/graphrag/index/operations/cluster_graph.py)
- Config docs: `max_cluster_size` "The maximum cluster size to export", `use_lcc` "Whether to only use the largest connected component". — [GraphRAG config docs](https://microsoft.github.io/graphrag/config/yaml/)

### Inferences
- With use_modularity=True and resolution=1.0, the classic modularity applies, so the resolution limit (merge when l_ij > K_i K_j / 2m) holds at every level. max_cluster_size=10 only forces recursive splitting of large communities. Whether it limits the merge effect at the lower levels is an open question, testable experimentally. With use_lcc=True, an injected edge that connects a small component to the LCC can also pull new entities into the index at all, which is a separate amplification channel (inference, untested).

### Gaps
- The path and dependency (graspologic vs graspologic_native) were checked only on the main branch. Earlier releases were not checked.
