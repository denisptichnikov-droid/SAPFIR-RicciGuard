"""Integration check for routing raw text through one of two frozen models."""
from gate24 import TitleGate
from chain25 import ChainIndex,mask_question
import numpy as np
docs=["Dawn Vale\nDawn Vale wrote the book The Teal Telescope.",
      "The Teal Telescope\nThe Teal Telescope was first published in 1946."]+[
      f"Map entry {i}\nSurvey section {i} describes an island and its northern shore." for i in range(72)]
queries=["In what year was the book by Dawn Vale first published?",
         "What book title about a telescope was first published in 1946?"]
gate=TitleGate(docs)
assert [gate.use_old(q) for q in queries]==[True,False]
queries+=["Dawn Vale and The Teal Telescope are related how?",
          "Which survey described Map entry 11?"]
engine=ChainIndex(docs)
responses=engine.search(queries)
e=engine.model.encode(queries+[mask_question(engine.old.G,q) for q in queries],
                    batch_size=64,normalize_embeddings=True,show_progress_bar=False)
Q,R=np.split(e,2)
a,b=engine.old.search(queries,Q,R),engine.new.search(queries,Q,R)
assert len(responses)==len(queries) and engine.search([])==[]
for q,old,new,row in zip(queries,a,b,responses):
    expected=old if gate.variants(q,old)[1] else new
    assert row["indices"]==expected
    assert row["complete_prefix"]==len(engine.new.packed(expected))
print("CHAIN_OK",[v["path"] for v in responses])
