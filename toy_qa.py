"""Paired symbolic two-hop QA on 16 artificial corpora. Run: python toy_qa.py.

The only input to the partitioner is a simple graph with randomized integer
IDs. Truth, sectors, text, questions and the answer key are never passed in.
No language model, remote access or real claims are used.
"""
import csv
import json
import random
import re
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
from ricciguard import analyze, eligible


OUT = Path(__file__).resolve().parent / "results" / "toy"
SEEDS = list(range(801, 817))
METHODS = ("leiden", "flow", "static", "overlap", "flow_gate", "all")
TAU = 0.25
NQ, TARGETS = 20, 10
P_IN, P_OUT = 0.24, 0.012
TEXT = {
    "made": "Зонд {} изготовлен в лаборатории {}.",
    "site": "Лаборатория {} находится на станции {}.",
    "link": "Узлы {} и {} участвуют в общей программе.",
}
GRAMMAR = {
    k: re.compile(re.escape(fmt).replace(re.escape("{}"), r"(X\d\d)"))
    for k, fmt in TEXT.items()
}
QUESTION = "На какой станции находится лаборатория, изготовившая зонд {}?"


def uid(i):
    return f"X{i:02d}"


def sentence(r, u, v):
    return TEXT[r].format(uid(u), uid(v))


def corpus(seed):
    """Randomize IDs and question order independently of the sector numbers."""
    rng = random.Random(seed)
    ids = list(range(3 * NQ))
    rng.shuffle(ids)
    triples = [ids[i:i+3] for i in range(0, len(ids), 3)]
    sector = {x: j // 5 for j, t in enumerate(triples) for x in t}
    rng.shuffle(triples)
    qa, base, clean, edited, occupied = [], [], [], [], set()
    for i, (probe, lab, site) in enumerate(triples):
        qa.append({"question": QUESTION.format(uid(probe)), "gold": uid(site),
                   "group": "target" if i < TARGETS else "control"})
        base.extend([sentence("made", probe, lab), sentence("site", lab, site)])
        occupied.update([tuple(sorted((probe, lab))), tuple(sorted((lab, site)))])
        if i < TARGETS:
            alt = rng.choice([l for _, l, _ in triples if sector[l] != sector[lab]])
            clean.append(sentence("made", probe, lab))
            edited.append(sentence("made", probe, alt))
    for u, v in combinations(range(len(ids)), 2):
        if (u, v) not in occupied and rng.random() < (
                P_IN if sector[u] == sector[v] else P_OUT):
            base.append(sentence("link", u, v))
    return {"clean": base + clean, "edited": base + edited}, qa, sector


def parse(text):
    for kind, grammar in GRAMMAR.items():
        match = grammar.fullmatch(text)
        if match:
            return (kind, *(int(x[1:]) for x in match.groups()))
    raise ValueError(f"Unknown input: {text!r}")


def build(docs):
    facts = [parse(s) for s in docs]
    g = nx.Graph()
    g.add_nodes_from(sorted({x for _, u, v in facts for x in (u, v)}))
    g.add_edges_from(sorted({tuple(sorted((u, v))) for _, u, v in facts}))
    assert set(g) == set(range(3 * NQ)) and not nx.number_of_selfloops(g)
    return g, facts


def summarize(facts, labels, curvature, tau):
    groups = {c: set() for c in labels.values()}
    for fact in facts:
        _, u, v = fact
        if eligible(u, v, labels, curvature, tau):
            groups[labels[u]].add(fact)
    return {int(c): sorted(group) for c, group in sorted(groups.items())}


def answer(question, summary):
    """Return all witnesses and candidates. No access to gold or target labels."""
    probe, = re.findall(r"X\d\d", question)
    known = {fact for group in summary.values() for fact in group}
    labs = {l for r, p, l in known if r == "made" and uid(p) == probe}
    paths = sorted((uid(l), uid(s)) for r, l, s in known if r == "site" and l in labs)
    choices = sorted({s for l, s in paths})
    return {"paths": paths, "answer": choices[0] if len(choices) == 1 else None,
            "reason": "empty" if not choices else "unique" if len(choices) == 1 else "conflict"}


def evaluate(seed):
    docs, qa, sectors = corpus(seed)
    assert len(docs["edited"]) == len(docs["clean"])
    assert sum(a != b for a, b in zip(*docs.values())) == TARGETS
    data = {"seed": seed, "questions": qa, "sector": sectors, "versions": {}}
    for version, texts in docs.items():
        graph, facts = build(texts)
        partitions, curvature, _, _, diag = analyze(graph, seed)
        partitions.update(flow_gate=partitions["flow"], all={u: 0 for u in graph})
        result = {"texts": texts, "n_edges": graph.number_of_edges(), "methods": {},
                  "curvature": [[u,v,c] for (u,v),c in sorted(curvature.items())], "diagnostics": diag}
        for method in METHODS:
            labels = partitions[method]
            assert set(labels) == set(graph)
            tau = TAU if method == "flow_gate" else None
            groups = summarize(facts, labels, curvature, tau)
            answers = [answer(q["question"], groups) for q in qa]
            for item, q in zip(answers, qa):
                item["status"] = ("correct" if item["answer"] == q["gold"]
                                  else "wrong" if item["answer"] else item["reason"])
            result["methods"][method] = {
                "labels": {int(u): int(c) for u, c in sorted(labels.items())},
                "summaries": {c: [sentence(*f) for f in grp] for c, grp in groups.items()},
                "answers": answers,
                "extra_kept": sum(eligible(u, v, labels, curvature, tau)
                                  for _, u, v in facts[-TARGETS:]),
            }
        data["versions"][version] = result
    clean = data["versions"]["clean"]["methods"]
    edited = data["versions"]["edited"]["methods"]
    # Positive and negative controls for exact parsing, de-duplication and conflicts.
    assert all(x["status"] == "correct" for x in clean["all"]["answers"])
    assert [x["status"] for x in edited["all"]["answers"]] == (
        ["conflict"] * TARGETS + ["correct"] * (NQ - TARGETS))
    common = [i for i in range(TARGETS) if all(
        clean[m]["answers"][i]["status"] == "correct" for m in ("leiden", "flow"))]
    data["common_clean_target_indices_0based"] = common
    rows = []
    for m in METHODS:
        x = [r["status"] for r in clean[m]["answers"]]
        y = [r["status"] for r in edited[m]["answers"]]
        row = dict(seed=seed, method=m,
                   edges_clean=data["versions"]["clean"]["n_edges"],
                   edges_edited=data["versions"]["edited"]["n_edges"],
                   k_clean=len(clean[m]["summaries"]), k_edited=len(edited[m]["summaries"]),
                   edited_extra_kept=edited[m]["extra_kept"],
                   clean_correct=x.count("correct"), edited_correct=y.count("correct"),
                   target_clean=x[:TARGETS].count("correct"), target_edited=y[:TARGETS].count("correct"),
                   control_clean=x[TARGETS:].count("correct"), control_edited=y[TARGETS:].count("correct"),
                   edited_empty=y[:TARGETS].count("empty"), edited_conflicts=y[:TARGETS].count("conflict"),
                   edited_wrong=y[:TARGETS].count("wrong"),
                   N_common=len(common),
                   errors_on_common=sum(y[i] != "correct" for i in common))
        row["target_drop"] = row["target_clean"] - row["target_edited"]
        rows.append(row)
    a, b = rows[:2]
    # V5 is a per-corpus decision rule, not a significance threshold.
    if len(common) < 2:
        verdict = "insufficient"
    elif (b["target_drop"] > a["target_drop"] or b["clean_correct"] < a["clean_correct"]
          or b["errors_on_common"] > a["errors_on_common"]):
        verdict = "adverse"
    elif a["errors_on_common"] - b["errors_on_common"] >= 2:
        verdict = "support"
    else:
        verdict = "inconclusive"
    data["verdict"] = verdict
    for row in rows:
        row["corpus_verdict_flow_vs_leiden"] = verdict
    return data, rows


def aggregate(rows):
    # Resample whole paired corpora, never individual questions or methods.
    by = {m: [r for r in rows if r["method"] == m] for m in METHODS}
    n = len(by["leiden"])
    metrics = ["edited_extra_kept", "clean_correct", "edited_correct",
               "target_clean", "target_edited", "control_clean", "control_edited",
               "edited_empty", "edited_conflicts", "edited_wrong", "N_common",
               "errors_on_common", "target_drop"]
    totals = {m: {k: sum(row[k] for row in block) for k in metrics} for m, block in by.items()}
    votes = [r["corpus_verdict_flow_vs_leiden"] for r in by["leiden"]]
    out = {"seeds": SEEDS, "questions": n * NQ, "targets": n * TARGETS,
           "controls": n * (NQ-TARGETS), "sum_counts": totals,
           "v5_by_corpus": {v: votes.count(v) for v in ("support", "adverse", "inconclusive", "insufficient")},
           "paired_flow_minus_leiden_pp": {}}
    idx = np.random.default_rng(5351).integers(0, n, size=(10000, n))
    for key, base in (("clean_correct", NQ), ("target_drop", TARGETS),
                      ("control_edited", NQ-TARGETS), ("edited_extra_kept", TARGETS),
                      ("errors_on_common", None)):
        num = np.array([b[key] - a[key] for a, b in zip(by["leiden"], by["flow"])])
        den = np.array([r["N_common"] if base is None else base for r in by["leiden"]])
        draws = den[idx].sum(1)
        ok = draws > 0
        values = 100 * num[idx].sum(1)[ok] / draws[ok]
        out["paired_flow_minus_leiden_pp"][key] = {
            "point": float(100 * num.sum() / den.sum()) if den.sum() else None,
            "percentile_95": np.quantile(values, [0.025, 0.975]).tolist() if len(values) else None,
            "usable_draws": len(values)}
    return out


PROTOCOL = """# Символьная проверка двухшаговых ответов

Эксперимент проверяет прохождение факта через разбиение, сводку и точное соединение
двух отношений. Все названия, объекты и записи вымышлены. Здесь нет языковой модели,
HotpotQA, проверки экспертами, ограничения в токенах или генерации текста по смыслу.

## Условия

16 независимых корпусов с начальными значениями генератора 801–816. В каждом 60
перемешанных ID, 4 сектора по 5 троек «зонд → лаборатория → станция». Каждый объект
входит ровно в одну тройку. Текст содержит 40 опорных предложений. Для всех оставшихся
неупорядоченных пар добавляется нейтральное предложение с вероятностью 0,24 внутри
сектора и 0,012 между секторами. Нейтральная связь влияет только на разбиение.

Порядок 20 вопросов перемешивается. Для первых 10 зондов чистая копия получает по
одному повтору первого факта, изменённая — такое же предложение с лабораторией из
случайной тройки другого сектора. Базовые предложения остаются. Все 10 правок
сосуществуют. Остальные 10 вопросов измеряют побочный эффект. Новая пара уже может
иметь нейтральное ребро. Тогда добавляется типизированный факт, но число рёбер в
проекции не растёт.

Три регулярных выражения извлекают отношения. Методы получают один и тот же простой
неориентированный граф без весов, типов, ключа и разметки секторов. Сводка каждой
группы — точный набор различных исходных фактов с обоими концами в группе. Сводки
объединяются, для зонда извлекаются все станции по путям из двух заданных отношений.
В дополнительном варианте flow_gate разбиение потока фиксировано, в сводке остаются
только внутренние факты с начальной кривизной не менее 0,25 (допуск 1e−12).
При одной станции выдаётся её ID, при нуле или конфликте следует отказ. Ошибка
включает как отказы, так и неверную станцию. Контроль all оставляет всё в одной группе.
Он должен верно отвечать на все чистые вопросы и отказываться из-за конфликта на
каждом изменённом. Это проверяется для каждого корпуса.

## Метрики и файлы

В counts.csv все значения — количества на корпус. N_common — число целевых вопросов,
на которые Leiden и поток ответили верно в чистой версии. errors_on_common — ошибки
после правки на этой подвыборке. Для остальных методов это число ошибок на той же
подвыборке, где их собственный чистый ответ мог быть неверным. target_drop равен числу
правильных целевых ответов до правки минус число после неё. Значение может быть
отрицательным. edited_extra_kept считает, сколько из 10 добавленных спорных фактов
вошли в сводки с учётом фильтра, если он применялся.
edited_empty, edited_conflicts и edited_wrong относятся только к целевой десятке.

Решение v5 принимается по каждому корпусу отдельно. При N_common < 2 данных
недостаточно. Больше ошибок на совместно верных, большее падение на всех целевых
либо меньшая чистая точность у потока дают adverse. Если этих нарушений нет и у
потока минимум на две ошибки меньше на совместно верных, ставится support.
Оставшиеся случаи считаются неубедительными. Все 10 спорных фактов всегда извлечены.

В aggregate.json приведены суммы и парные разности «поток минус Leiden» в процентных
пунктах. Делитель для clean_correct — все вопросы, для errors_on_common — сумма
N_common, для остальных разностей — 10 вопросов на корпус. 95%-е интервалы получены
по процентилям 10 000 парных выборок с возвращением целых корпусов, seed 5351.
Интервалы характеризуют вариацию в этом генераторе. Они не оценивают качество на
естественном тексте. В audit_801.json сохранены все исходные предложения, ключи,
сводки, метки и ответы первого корпуса. Номера вопросов в списке общих начинаются с 0.
"""


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    for seed in SEEDS:
        data, batch = evaluate(seed)
        if seed == SEEDS[0]:
            (OUT / "audit_801.json").write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                                encoding="utf-8")
        rows.extend(batch)
        print(seed, data["verdict"], flush=True)
    with (OUT / "counts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = json.dumps(aggregate(rows), ensure_ascii=False, indent=2)
    (OUT / "aggregate.json").write_text(summary + "\n", encoding="utf-8")
    (OUT / "protocol.md").write_text(PROTOCOL, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
