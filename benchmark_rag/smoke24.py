"""Integration check for routing raw text through one of two frozen models."""
from gate24 import TitleGate,route
docs=["Dawn Vale\nDawn Vale wrote the book The Teal Telescope.",
      "The Teal Telescope\nThe Teal Telescope was first published in 1946."]+[
      f"Map entry {i}\nSurvey section {i} describes an island and its northern shore." for i in range(72)]
queries=["In what year was the book by Dawn Vale first published?",
         "What book title about a telescope was first published in 1946?"]
gate=TitleGate(docs)
assert [gate.use_old(q) for q in queries]==[True,False]
answers=route(docs,queries)
assert len(answers)==2
for ids in answers:
    assert len(set(ids))==len(ids)==5
    assert min(ids)>=0 and max(ids)<len(docs)
print("RAW_ROUTING_OK",answers)
