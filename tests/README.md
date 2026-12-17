# Тесты RicciGuard

Здесь собраны 17 проверок v0.4.0. Они проверяют расчёты и работу программы. Сравнение качества методов на данных приведено в [отчёте](../REPORT_v0.4.0.md), численные результаты лежат в [results/](../results/).

## Быстрый запуск

Выполняйте команды из **корня репозитория**, где лежат `requirements.txt` и `reproduce_v4.py`. Проверенное окружение — Python 3.14. В Windows команду `python` можно заменить на `py -3.14`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -t . -v
```

В полной публичной копии ожидаются `Ran 17 tests` и `OK` без пропусков. После установки зависимостей тесты работают без сети. Обучение и повторный расчёт экспериментов для обычного запуска не нужны.

| Что запустить | Число тестов | Команда из корня |
|---|---:|---|
| [Перенос и кривизна](test_multiscale.py) | 6 | `python -m unittest -v tests.test_multiscale` |
| [Разрезы и ROC AUC](test_multi_metrics.py) | 5 | `python -m unittest -v tests.test_multi_metrics` |
| [Гибрид и сохранённые результаты](test_hybrid4.py) | 6 | `python -m unittest -v tests.test_hybrid4` |

Ниже у каждой проверки есть отдельная команда. Результат `ok` означает, что все условия этой проверки выполнены.

## Многомасштабная кривизна

В [multiscale.py](../multiscale.py) для каждого ребра хранится транспортная стоимость $W_1$. На единичном ребре $\kappa_t=1-W_1$. Чем больше стоимость, тем раньше рассматриваем ребро для разреза.

### Независимый расчёт переноса

Сравнивает все рёбра пяти малых графов с прямым решением задачи оптимального переноса. Проверяет 198 сочетаний ребра и масштаба с абсолютным допуском `2e-9`.

```bash
python -m unittest -v tests.test_multiscale.TestMultiscale.test_all_edges_against_independent_lp
```

### Связь с первым шагом потока

Проверяет на каждом ребре, что при одном ленивом шаге стоимость равна единице минус начальная кривизна классического потока.

```bash
python -m unittest -v tests.test_multiscale.TestMultiscale.test_t1_is_one_minus_initial_curvature
```

### Чётность обычного блуждания

На двудольных графах после восьми обычных шагов стоимость должна быть не меньше единицы с учётом допуска. Для двух вершин она равна 1 без удержания и 0 с удержанием.

```bash
python -m unittest -v tests.test_multiscale.TestMultiscale.test_nonlazy_bipartite_parity_and_pair
```

### Точное значение на треугольнике

Сверяет стоимость на каждом ребре треугольника с формулой $(1/4)^t$ для ленивого блуждания и $(1/2)^8$ для восьми обычных шагов.

```bash
python -m unittest -v tests.test_multiscale.TestMultiscale.test_triangle_closed_form
```

### Переименование вершин

Меняет метки на непоследовательные и отрицательные числа, переставляет вершины и рёбра. Проверяет совпадение стоимостей после восстановления соответствия, включая граф с изолированной вершиной.

```bash
python -m unittest -v tests.test_multiscale.TestMultiscale.test_permutation_with_isolate_and_nonconsecutive_ids
```

### Графы без рёбер

Проверяет, что на графах с 0, 1 и 5 изолированными вершинами для каждого масштаба возвращается пустой словарь рёбер.

```bash
python -m unittest -v tests.test_multiscale.TestMultiscale.test_no_edges
```

## Разбиения и ROC AUC

В [multi_metrics.py](../multi_metrics.py) один проход строит кривую для всех достижимых чисел групп $K$. Тесты сопоставляют её с отдельным разбиением для каждого $K$, а AUC сверяют с прямым попарным подсчётом.

### Опоры без прямого ребра

Проверяет граф с несколькими компонентами и изолированной вершиной. Для разрывов учитываются все опорные пары, а для AUC по опорам учитываются только реальные рёбра.

```bash
python -m unittest -v tests.test_multi_metrics.MultiMetrics.test_isolates_and_disconnected_nonedge_supports
```

### Равные оценки и пересечение меток

Проверяет округление до 12 знаков, повтор одного ребра в двух направлениях и пересечение списков вставок и опор. При равных оценках обе AUC должны быть 0,5.

```bash
python -m unittest -v tests.test_multi_metrics.MultiMetrics.test_rounded_ties_and_overlapping_marks
```

### Пустые классы

Проверяет пустой граф, изолированные вершины, отсутствие вставок или отсутствие отрицательных примеров. Если нет пары классов для сравнения, AUC должна быть `None`.

```bash
python -m unittest -v tests.test_multi_metrics.MultiMetrics.test_empty_classes_and_edgeless_graphs
```

### Все допустимые числа групп

На 40 случайных графах с фиксированным начальным значением `80165` сверяет для каждого $K$ метки групп, обе AUC и всю кривую числа оставшихся вставок и разорванных опор.

```bash
python -m unittest -v tests.test_multi_metrics.MultiMetrics.test_random_partitions_every_k
```

### Ошибочные входы

Ожидает `ValueError` для недостижимого $K$, пропущенной оценки, чужого ребра, ключа с обратным порядком вершин или оценки `NaN`.

```bash
python -m unittest -v tests.test_multi_metrics.MultiMetrics.test_invalid_inputs
```

## Разрешение конфликтов внутри Leiden

В [hybrid4.py](../hybrid4.py) правила выбирают один объект из двух кандидатов. `typed_degree` учитывает число входящих субъектов заданного типа, затем степень. `typed_gate` при сохранившейся ничьей сравнивает длины рёбер после потока.

### Ничьи и выдача списка

Проверяет выбор по длине и по начальной кривизне при равных структурных признаках, допуск для почти равных длин и сохранение всех доступных объектов в режиме списка.

```bash
python -m unittest -v tests.test_hybrid4.SelectorTest.test_equal_anchors
```

### Приоритет признаков

Проверяет, что при противоречии признаков правило `typed_gate` следует числу входящих субъектов, а `gate` следует степени. Объект с ID `0` считается допустимым ответом.

```bash
python -m unittest -v tests.test_hybrid4.SelectorTest.test_precedence_and_zero_id
```

### Альтернативные правила

На малом графе проверяет выбор по числу соседей-листьев, сумме обратных степеней соседей и числу общих соседей.

```bash
python -m unittest -v tests.test_hybrid4.SelectorTest.test_controls
```

### Нет пути, несколько путей и лишний кандидат

Проверяет отказ при отсутствии полного пути или при трёх разных ответах. Два пути к одному объекту должны давать единственный ответ.

```bash
python -m unittest -v tests.test_hybrid4.SelectorTest.test_abstention_and_duplicate_paths
```

### Парный бутстрэп

Для примера из двух наблюдений ожидает разность 0 и границы интервала −50 и +50 п.п. При нулевом знаменателе оценка отсутствует и число использованных перевыборок равно нулю.

```bash
python -m unittest -v tests.test_hybrid4.SelectorTest.test_bootstrap
```

### Сверка с сохранёнными прогнозами

Считывает построчные прогнозы четырёх наборов данных. Проверяет порядок запусков, неизменность чистых однозначных ответов и сохранение доступных списков. Для случайных и циклических вставок восстанавливает число ничьих, верных и неверных решений и разность в п.п. из [selector_effects.csv](../results/hybrid4/selector_effects.csv).

```bash
python -m unittest -v tests.test_hybrid4.SelectorOutputTest.test_reconstruct_primary_and_clean
```

## Если пропущена проверка сохранённых результатов

Для последнего теста нужны [selector_effects.csv](../results/hybrid4/selector_effects.csv) и четыре файла `selector_*.jsonl` из [results/hybrid4/](../results/hybrid4/). Отсутствие JSONL приводит к `skipped`, отсутствие CSV даёт ошибку чтения. Восстановите эти файлы из той же версии репозитория. Чтобы пересчитать их, запустите в отдельной копии проекта следующие команды. Первая перезапишет результаты гибрида.

```bash
python hybrid4.py
python -m unittest -v tests.test_hybrid4.SelectorOutputTest.test_reconstruct_primary_and_clean
```

## Отдельная сверка отчёта и статьи

Из корня проекта можно дополнительно проверить 44 строки и 20 парных интервалов по [эталонным таблицам](../snapshot/), а также сверить [сгенерированные таблицы и координаты рисунка](../paper/generated/) с CSV. Эти команды не входят в 17 тестов.

```bash
python check_snapshot.py
python paper_results.py --check
```
