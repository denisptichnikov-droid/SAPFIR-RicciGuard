# Тесты RicciGuard

Здесь собраны 17 исходных проверок v0.4.0, 7 дополнительных проверок ревью и 3 проверки папки `ablation_real/`. Добавлены 13 тестов выбора масштаба и оценки результатов. Они проверяют расчёты и работу программы. Сравнение качества методов на данных приведено в [отчёте](../REPORT_v0.4.0.md), численные результаты лежат в [results/](../results/).

## Быстрый запуск

Выполняйте команды из **корня репозитория**, где лежат `requirements.txt` и `reproduce_v4.py`. Проверенное окружение — Python 3.14. В Windows команду `python` можно заменить на `py -3.14`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -t . -v
```

В полной публичной копии ожидаются `Ran 40 tests` и `OK` без пропусков. После установки зависимостей тесты работают без сети. Обучение и повторный расчёт экспериментов для обычного запуска не нужны.

| Что запустить | Число тестов | Команда из корня |
|---|---:|---|
| [Перенос и кривизна](test_multiscale.py) | 6 | `python -m unittest -v tests.test_multiscale` |
| [Разрезы и ROC AUC](test_multi_metrics.py) | 5 | `python -m unittest -v tests.test_multi_metrics` |
| [Гибрид и сохранённые результаты](test_hybrid4.py) | 6 | `python -m unittest -v tests.test_hybrid4` |
| [Проверка результатов ревью](test_review_v04.py) | 3 | `python -m unittest -v tests.test_review_v04` |
| [Цепочки и ответы после вставок](test_review_joint.py) | 2 | `python -m unittest -v tests.test_review_joint` |
| [Случайный порядок на 2Wiki](test_random_k.py) | 1 | `python -m unittest -v tests.test_random_k` |
| [Случайный порядок на HotpotQA](test_hotpot_random.py) | 1 | `python -m unittest -v tests.test_hotpot_random` |
| [Абляция и детектор на реальных данных](test_ablation_real.py) | 3 | `python -m unittest -v tests.test_ablation_real` |
| [Выбор масштаба](test_scale_choice.py) | 7 | `python -m unittest -v tests.test_scale_choice` |
| [Сравнение масштабов](test_scale_benchmark.py) | 6 | `python -m unittest -v tests.test_scale_benchmark` |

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

## Дополнительные проверки ревью 05783fa

### Одинаковая доля разорванных опор

Проверяет выбор наименьшей доли оставшихся вставок при одинаковом ущербе, интерполяцию между достижимыми точками и отказ от экстраполяции. Повторяет пример с посредничеством при `seed=1` на модельном графе.

```bash
python -m unittest -v tests.test_review_v04.ReviewTests.test_equal_damage
```

### Парные сравнения предфильтра

Восстанавливает все 16 строк [сводки](../results/review_v04/prefilter_summary.csv) по 256 [наблюдениям](../results/review_v04/prefilter_runs.csv), включая знаменатели и границы парных интервалов. Чистые запросы и изменённые цели проверяются отдельно.

```bash
python -m unittest -v tests.test_review_v04.ReviewTests.test_paired_prefilter_summary
```

### Исходы запросов и совместное событие HotpotQA

Проверяет, что четыре категории ответа покрывают все изменённые цели. На HotpotQA считает вопросы, в которых обе опоры остались вместе и вставка отделена. Для κ₁₆ таких вопросов 30, для Leiden 27.

```bash
python -m unittest -v tests.test_review_v04.ReviewTests.test_outcome_totals_and_joint_event
```

### Верный ответ при сохранённой ложной связи

Строит две двухшаговые цепочки с разными ответами. Если разрез отделяет только второй шаг конкурирующей цепочки, ответ верный, но совместного успеха нет. Проверяет изменение показателя после отсечения вставки и отказ при несоответствии правки цели.

```bash
python -m unittest -v tests.test_review_joint.JointTests.test_correct_with_inserted_edge_retained
```

### Парные сравнения после вставок

Восстанавливает все 44 строки [сводки](../results/review_v04/joint_summary.csv) по [704 наблюдениям](../results/review_v04/joint_runs.csv). Проверяет равенство K в контроле, знаменатели, разбиение на цели и остальные вопросы, попарные расхождения и интервалы.

```bash
python -m unittest -v tests.test_review_joint.JointTests.test_reconstruct_paired_summary
```

### Влияние числа групп и порядка рёбер на 2Wiki

Проверяет 16 серий по 32 перестановки. Повторяет первый случайный разрез при обоих значениях K и сверяет восемь [парных сравнений](../results/review_v04/random_k_summary.csv) с сохранёнными наблюдениями.

```bash
python -m unittest -v tests.test_random_k.RandomKTest.test_paired_orders_and_seed_summary
```

### Случайный разрез на HotpotQA

Проверяет три конфигурации опор и вставки, знаменатели и числа успешных вопросов для κ₁₆ и Leiden. Сверяет разности с [таблицей по 512 повторам](../results/review_v04/hotpot_random.csv). Для полного пересчёта используйте `python -m review_v04.hotpot_random`.

```bash
python -m unittest -v tests.test_hotpot_random.HotpotRandomTest.test_support_is_not_joint_success
```

## Отдельная сверка отчёта и статьи

Из корня проекта можно дополнительно проверить 44 строки и 20 парных интервалов по [эталонным таблицам](../snapshot/), а также сверить [сгенерированные таблицы и координаты рисунка](../paper/generated/) с CSV. Эти команды не входят в набор тестов.

```bash
python check_snapshot.py
python paper_results.py --check
```

## Абляция и детектор (ablation_real)

- `DetectorStatsTest` проверяет TPR при заданной доле ложных срабатываний и AUC. Случаи: идеальное ранжирование, обратное ранжирование, один ложный кандидат выше вставок, все баллы равны. В последнем случае ожидаются AUC 0,5 и TPR, равный доле FPR.
- `TotalVariationTest` сверяет `tv_scores` с прямым определением ½‖e_xPᵗ − e_yPᵗ‖₁ на графе с циклом и двумя компонентами.
- `StoredOutputsTest` сверяет AUC из `results/detector_*.txt` с `results/multiscale/auc.csv` v0.4.0.

## Выбор масштаба и сравнение с базовыми методами

Команда `python -m unittest -v tests.test_scale_choice` запускает семь проверок. Чтобы выполнить одну, добавьте `.TestScaleChoice.` и имя к `tests.test_scale_choice`. Например, `python -m unittest -v tests.test_scale_choice.TestScaleChoice.test_lower_edge_median`.

| Проверка | Что должно выполняться |
|---|---|
| `test_best_time_exhaustive_grid` | Оптимум для пары собственных чисел совпадает с прямым перебором, включая почти равные значения |
| `test_invalid_mode_pairs` | Модуль отклоняет неверный порядок и диапазон, NaN и бесконечность |
| `test_block_against_powered_walk` | Прямая диагонализация степеней матрицы перехода даёт тот же выбор на циклах и нерегулярном графе |
| `test_edgeless_graphs_and_forests` | Пустые графы и леса получают время 1 |
| `test_lower_edge_median` | Вес компоненты равен числу рёбер, при равном числе голосов выбирается меньшая медиана |
| `test_relabeling_isolates_and_no_mutation` | Перенумерация и изоляты не влияют на время, входной граф сохраняется |
| `test_path_counterexample_to_universal_auc_optimum` | Две разметки одного пути дают несовместимые оптимумы AUC |

Команда `python -m unittest -v tests.test_scale_benchmark` запускает ещё шесть проверок. Для одной проверки используйте `python -m unittest -v tests.test_scale_benchmark.TestScaleBenchmark.test_previous_curves_and_document_joint`, заменив последнее имя на нужное.

| Проверка | Что должно выполняться |
|---|---|
| `test_unseen_edges_and_shared_hub_edits` | Исключены старые физические вставки, обратное переименование работает в обеих ориентациях, цели совпадают в двух вариантах 2Wiki на первом новом seed |
| `test_tv_against_dense_powers` | Полная вариация совпадает с расчётом через плотные матрицы |
| `test_tied_roc_and_vertical_segment` | На ROC корректно обработаны одинаковые баллы и вертикальная ступень при известном бюджете |
| `test_recorded_scale_choices` | Все серии и методы на месте, адаптивная строка совпадает с выбранным фиксированным временем отдельно до и после вставок |
| `test_previous_curves_and_document_joint` | Обе оценки при 40% совпадают с таблицами v0.4.0, подтверждены 65 опор и числа совместных успехов на HotpotQA |
| `test_oracle_and_paired_differences` | Размеченная граница достижимости соблюдена для каждой метрики, разности в таблице интервалов арифметически верны |

[Протокол выбора масштаба](../SCALE_PROTOCOL.md) · [Результаты и воспроизведение](../results/scale/README.md)
