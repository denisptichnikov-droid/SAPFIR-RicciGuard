"""Export one namespaced table per role. No answer columns in model inputs."""
from expansion import cases
from expansion.benchmark import write


def tables():
    triples, queries, gold = [], [], []
    for panel in (*cases.PANELS, *cases.WEBKB):
        facts, qs = cases.load(panel)
        for u, relation, v in facts:
            triples.append(dict(panel=panel, src=u, relation=relation, dst=v))
        for i, ((u, r, s), (v, z)) in enumerate(sorted(qs.items())):
            qid = f"{panel}.{i:04d}"
            queries.append(dict(panel=panel, qid=qid, start=u, first=r, second=s))
            gold.append(dict(panel=panel, qid=qid, via=v, answer=z))
    return triples, queries, gold


if __name__ == "__main__":
    facts, questions, answers = tables()
    out = cases.CACHE / "typed"
    out.mkdir(parents=True, exist_ok=True)
    write(out / "facts.csv", facts)
    write(out / "questions.csv", questions)
    write(out / "gold.csv", answers)
    print(len(facts), "facts,", len(questions), "questions,", len(answers), "answer keys")
