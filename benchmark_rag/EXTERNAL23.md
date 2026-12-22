# External check of the frozen MuSiQue models

This check was specified after seeing the MuSiQue results. Reuse the two previously published 1,600-question evaluation pools from REPORT22. These are familiar benchmarks. Do not select, refit, or blend a new model on them.

On each of HotpotQA and 2Wiki compare the two released portable models trained only on the same 1,000 MuSiQue questions (musique23 versus musique from results22). Primary quantity is paired change in complete support in the packed prefix under the same 5-passage and 1,024-token cap. Also report recall and compare against the original portable control for each corpus, pooled for HotpotQA and 2wikimultihopqa for 2Wiki. Use 5,000 paired resamples of the original shared-support components. Require positive lower 95% limits for both matched MuSiQue comparisons before claiming consistent improvement across corpora. Report both datasets even on failure. This check is for retrieval only.
