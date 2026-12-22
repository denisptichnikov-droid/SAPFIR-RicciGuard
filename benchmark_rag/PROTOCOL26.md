# Frozen test of pair retrieval

Decision fixed after the pilot on the three previously published pools of study 25. The 25 pilot variants are exploratory. Use exactly shared_clique from pilot26.py for the main test. Do not select an alternative after observing the new outcomes.

## Population and training

Training uses only the historical 1,000 MuSiQue labels. Match the three out-of-fold document scores used to train set38. Never drop a training query that lacks some necessary documents in its first 14. For every unordered pair within those 14, target 1 when the documents belong to two distinct support groups, including cases with more remaining groups. Fit the frozen 70-step small tree ensemble on all 91,000 examples. At test time score each of 91 pairs and select the ordered five-document subset with largest sum of pair scores inside the admitted prefix. All candidate lists, 14-way shortlists, token counts, position order and the 1,024-token limit are frozen across final-stage interventions. The new method is one pass over the 64 candidates, with no switch.

Core pools are MuSiQue E (1,411 new questions, 750/442/219 by hop count because only 219 four-hop questions remained), 2Wiki (next 1,600), and HotpotQA (next 1,100). All are drawn after earlier evaluation blocks. In the first attempt at data preparation, the preset 238 four-hop quota was exhausted and raised an assertion. Replace the shortfall by the next 19 two-hop questions in hash order. No results were computed with the unfilled quota. Check for question overlap with the previous archives. Shared evidence is allowed and handled in the interval estimates.

Additional zero-shot stress tests, kept separate from the core macro average, are QASC validation in the combined train and validation sentence pool without choices, news MultiHop-RAG with at least two distinct supporting URLs and FRAMES with a pinned snapshot. Use only a title and first 100 body words on the last two. They assess source identification, not evidence span retrieval. Keep impossible FRAMES examples in the denominator and also report 2 to 5 source examples. No reader generation. No benchmark-specific model fitting.

## Criteria

Primary endpoint is retrieval of every annotated support group in the packed context. Give the three core benchmarks equal weights. Require all of the following to call the method a substantial simplification at improved quality.
1. At least +2 pp average over full set38, at least +1 pp over the same pipeline stopped before the set stage (first5), at least +1 pp over the previously confirmed chain router, with a positive paired lower 95% bound for each comparison.
2. On each core dataset the lower 95% bound versus chain must exceed -2 pp.
3. At most one tenth of the number of learned set evaluations versus set38. Report actual CPU timing separately. Do not infer end-to-end speedup from this ratio.

For mechanism, compare the primary model to cos_clique (refit without rare lexical pair overlaps), local_clique (endpoint features), and shared_mass (same scores with just degree selection). Claim a material contribution beyond the strength of the individual vertices only if macro gain is at least +0.5 pp with a positive lower bound over both shared_mass and the exact fixed-cardinality additive projection preserving every row sum. Require positive gain also over refitting with only the two row strengths of raw lexical connections in place of their pair identity. Measure the effect of conserving weighted strengths while perturbing edge assignment. State which graph features remain upstream in every control. The role of higher-order information in the old set model will be checked by linear projections preserving each marginal by size or all pair marginals by size. Projections may be signed. They are score interventions, not probability distributions. Additional mechanistic comparisons are exploratory.

Bootstrap the paired differences 5,000 times over whole connected components sharing any support (also shared subquestion IDs on MuSiQue); use separate fixed random streams per dataset. Report component counts and largest shares. Suppress inferential claims on external tests with one giant group or very low effective group count. Secondary slices and additional baselines are descriptive. No tuning on confirmation outcomes.
