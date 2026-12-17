# Граф из тестовых данных Microsoft GraphRAG

Источник — тестовые таблицы [microsoft/graphrag, ревизия 9f837908](https://github.com/microsoft/graphrag/tree/9f837908c0cac04e3673f52db5f64800ac1cadb9/tests/verbs/data) для «Рождественской песни» Чарльза Диккенса. В граф включены также метаданные издания. Используем готовую структуру, опубликованную в репозитории Microsoft. Извлечение сущностей и отношений не запускалось. Существование ребра в выгрузке не удостоверяет истинность утверждения.

| Таблица | Git blob SHA-1 | Проекция |
|---|---|---|
| [entities.csv](https://github.com/microsoft/graphrag/blob/9f837908c0cac04e3673f52db5f64800ac1cadb9/tests/verbs/data/entities.csv) | `a0bd2e7f8971c6632a1f4f9d62610718792d625b` | [entities.json](entities.json) |
| [relationships.csv](https://github.com/microsoft/graphrag/blob/9f837908c0cac04e3673f52db5f64800ac1cadb9/tests/verbs/data/relationships.csv) | `ed81af0e8071350627082d05fe4381e6eac427df` | [relationships.json](relationships.json) |

Сохраняются только числовые поля. Строка сущности содержит номер, тип (1 — PERSON, 2 — GEO, 3 — EVENT, 4 — ORGANIZATION, 0 — нет записи) и множество исходных текстовых единиц. Строка отношения содержит номера двух сущностей, вес и множество текстовых единиц. Всего 42 идентификатора текстовых единиц, общая нумерация с нуля по возрастанию исходных строковых ID. Совпадение имён концов с именами сущностей строгое. Для 529 строк сущностей берём human_readable_id. Ещё 32 имени из отношений получают номера с 529 по 560 по алфавиту.

В опыте 978 записей отношений дают 935 разных неориентированных рёбер на 560 вершинах. Одна из 529 сущностей не участвует в отношениях. Веса и направления отбрасываем, множества текстовых единиц дублирующихся рёбер объединяем. У графа 8 компонент и 244 моста.

## Протокол

В [скрипте](../../graphrag_surgery.py) 12 серий с seed 25001–25012. В каждой перемешиваем все упорядоченные пути из двух рёбер с общей текстовой единицей и известным типом средней вершины. Для пути $u,v,z$ равновероятно выбираем $w$ из исходной компоненты с типом $v$, отличную от всех трёх вершин и не смежную с $u$. Объединения источников сущности и её инцидентных связей для $u$ и $w$ не пересекаются. При отсутствии вариантов пропускаем путь. У 20 отобранных путей разные начала, 20 новых рёбер $uw$ добавляются одновременно. За все серии 240 разных вставок, 237 различных упорядоченных путей и 163 начальные вершины. Одна средняя вершина встречается в 65 путях. Отсутствие общего источника не доказывает ложность. Это проверка искусственных структурных вставок на реальном графе. Идентификаторы вершин фиксированы.

Leiden запускаем отдельно до и после изменений. При том же числе групп сравниваем разрезы по длинам потока за 10 итераций, по кривизне и полной вариации за 16 шагов ленивого блуждания, по посредничеству и Jaccard. Для потока и кривизны проверяем [предфильтр](../../prefilter/prefilter.py) перед Leiden. Снимаем 5% рёбер с наибольшим баллом подозрительности, с округлением числа до ближайшего целого. Каждому гибриду сопоставляем прямой разрез по тому же баллу до числа групп гибрида. Все исходные связи внутри итоговых сообществ доступны, в том числе временно снятые.

В [исходных счётчиках](../../results/graphrag/runs.csv) clean и post означают число опорных путей, все три вершины которых вместе до и после вставок. Показатель separated считает разделённые вставки. Совместный успех joint требует одновременно сохранить путь и отделить вставку от начала этого пути. В [парных оценках](../../results/graphrag/summary.csv) доли приведены в процентах, разности в процентных пунктах. k0 и k1 измеряются в группах. Интервалы 95% рассчитаны по 10 000 парных бутстрэп-выборок целых серий с seed 41312, без поправки на множественные сравнения. Они условны на одной книге. Поддержка общей текстовой единицей не даёт разметку правильных ответов. Измерена доступность путей при одноуровневом разбиении, генерация ответов и штатный иерархический поиск GraphRAG не проверялись.

## Воспроизведение

Для эксперимента достаточно числовых проекций в репозитории. Выполните в корневой папке проекта после установки зависимостей.

```bash
python graphrag_surgery.py
python graphrag_surgery.py --summarize
python -m unittest -v tests.test_graphrag_surgery
```

Первая команда выполняет расчёт, вторая пересобирает итоговую таблицу из счётчиков. Для независимой сверки проекций скачайте два исходных CSV без изменения окончаний строк в отдельную папку и передайте путь к ней вместо `csv_dir`.

```bash
python data/graphrag/project.py csv_dir --check
```

## Лицензия источника

[LICENSE](https://github.com/microsoft/graphrag/blob/9f837908c0cac04e3673f52db5f64800ac1cadb9/LICENSE)

    MIT License

    Copyright (c) Microsoft Corporation.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE
