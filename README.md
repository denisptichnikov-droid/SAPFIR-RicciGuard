# RicciGuard · SAPFIR · сравнение двух этапов

**Вариант 4 для защиты** · [Статья, 5 страниц](paper/RicciGuard_TwoStages.pdf) · [Презентация, 3 слайда](presentation/RicciGuard_TwoStages.pdf) · [Речь и вопросы жюри](presentation/talks/two_stages_talk.txt)

[Ревью четырёх вариантов и команды воспроизведения](review/README.md) · [12 правил при одинаковом доступе к путям](review/race.csv) · [Повтор на тестовом графе Microsoft](review/microsoft/README.md) · [Предложение Антона](presentation/COMPARE_two_surgeries.md)

На шести графах фактов мы отделили влияние разбиения от выбора пути. При полном доступе к путям порог по потоку повысил полезность на пяти графах. Внутри одних и тех же сообществ Leiden после поправки Холма преимущество перед отказом при конфликте сохранилось только на 2Wiki. Там выше полезность у простого правила по числу субъектов. Качество генерации языковой модели не измеряли.

Из корня проекта `python review/check_release.py` сверяет числа в статье и на слайдах с опубликованными CSV. Отдельно доступны [статья Антона о пороге](paper/RicciGuard_SAPFIR.pdf), [вариант 3 о разрезе](paper/RicciGuard_Surgery_Paper.pdf) и [исходная v0.4.0](https://github.com/denisptichnikov-droid/SAPFIR-RicciGuard/blob/a54e3f308081cb53b2c999517d5df2860a79dcde/paper/RicciGuard_SAPFIR.pdf).

## Материалы проекта

[Статья о пороге в PDF](paper/RicciGuard_SAPFIR.pdf) · [Исходники статьи](paper/) · [Сборка LaTeX](paper/README.md) · [Результаты экспериментов](results/)

[Ревью и выводы после v0.4.0](review_v04/README.md) · [Таблицы ревью](results/review_v04/) · [Слайды защиты и LaTeX](presentation/) · [Обсуждение v0.5.0](https://github.com/denisptichnikov-droid/SAPFIR-RicciGuard/pull/1)

## Проверка гибрида при индексации

[Сравнить три доклада](presentation/COMPARE.md) · [Слайды](presentation/RicciGuard_Surgery.pdf) · [Речь на пять минут](presentation/talks/variant3_surgery_talk.txt) · [Статья](paper/RicciGuard_Surgery_Paper.pdf)

При временном удалении 5% рёбер до Leiden ни классический поток, ни многомасштабная кривизна не выполнили одновременно требования к целевой, общей и чистой точности ни на одном из десяти наборов серий. На графе из Microsoft GraphRAG у κ₁₆ с Leiden было 123 отсечения против 102 у Leiden. Если требовать также сохранения опорной цепочки, остаётся 64 против 57 из 240. Интервал для разности включает ноль. Качество генерации не измерялось.

[Метод и парные сравнения](results/hybrid_index/) · [Граф Microsoft](data/graphrag/SOURCES.md) · [HotpotQA](results/hotpot_filter/) · [Поток при разрезе](results/flow_effect/) · [Отбор конкурирующих путей](results/surgery/) · [Запуск тестов](tests/)

## Исходный эксперимент v0.4.0

Можно ли разрезать подброшенную связь в графе фактов и сохранить оба шага, нужных для ответа?

[Отчёт с интервалами](REPORT_v0.4.0.md) · [Протокол](MULTISCALE_PROTOCOL.md) · [Математика и литература](MULTISCALE_SOURCES.md) · [Анализ конфликтов внутри Leiden](HYBRID4_RESULTS.md)

**При числе групп, выбранном Leiden, устойчивого преимущества у κ₁₆ нет.** На географическом графе правильный ответ сохранился на 120 из 768 изменённых целей у κ₁₆, на 249 у Leiden и на 435 у классического потока. На 2Wiki разность κ₁₆ и Leiden равна −1,04 п.п. с парным 95%-м интервалом от −2,73 до +0,52 п.п. На HotpotQA проверяется совместная доступность двух статей.

**При одинаковом ущербе опорным связям вывод меняется.** Если допустить разрыв 40% опор на географии, κ₁₆ оставляет внутри групп 10,75% вставок, а посредничество рёбер — 54,41%. На 2Wiki лучшие показатели у κ₁. Эта диагностика использует размеченные опоры для выбора числа групп. В рабочей системе их заранее не знают.

![Доля вставок внутри сообществ при изменении числа разорванных опор](results/multiscale/curves.svg)

## Что обсудить перед v0.5.0

В [новом сравнении](review_v04/README.md) на 2Wiki при 5% фильтрации и одинаковом числе групп прямой разрез Flow даёт 465 верных ответов против 462 у Prefilter + Leiden. На Geo у κ₁₆ после фильтрации 2% рёбер чаще одновременно сохраняется цепочка и отделяется вставка, но точность по всем вопросам при том же числе групп падает с 73,56% до 42,23%.

[В черновике PR #1](https://github.com/denisptichnikov-droid/SAPFIR-RicciGuard/pull/1/files) можно предложить другие правила выбора числа групп, тестовые графы и допустимые потери точности. Пороговые значения ещё обсуждаются.

## Как проверить результат

| Вопрос | Код и данные |
|---|---|
| Что изменилось относительно v0.3.0? | [Фиксированная метрика и шесть вариантов блуждания](multiscale.py), [проверка переноса независимым решателем](tests/test_multiscale.py), [исходные сравнения](results/external/) |
| Как считаются разрезы и равные оценки? | [Все достижимые числа групп](multi_metrics.py), [тесты](tests/test_multi_metrics.py), [параметры опытов](multi_run.py) |
| По каким строкам построены таблицы? | [Результаты по запускам и вопросам](results/multiscale/), [сводка](multi_summary.py), [проверяемые показатели](snapshot/) |
| Где смотреть результаты? | [Ответы и потери](results/multiscale/answers.csv), [AUC](results/multiscale/auc.csv), [40% разрывов](results/multiscale/at40.csv), [все кривые](results/multiscale/curves.csv) |
| Какие данные использованы? | [2Wiki](data/twowiki/SOURCES.md), [дополнительные сущности](data/heldwiki/SOURCES.md), [география](data/geo/SOURCES.md), [HotpotQA](data/hotpot/SOURCES.md). Для каждой проекции описаны отбор, происхождение и ограничения. |

Изменения графов моделируются программно. Правильность на графах фактов устанавливается точным соединением двух отношений. Полный поиск GraphRAG и генерация текстового ответа не проверялись.

## Воспроизведение

В [папке tests](tests/) собраны 72 автоматические проверки. Для каждой есть описание и команда запуска. Исходы экспериментов хранятся отдельно в [results/multiscale](results/multiscale/), [results/external](results/external/) и [results/hybrid4](results/hybrid4/). Журналы запусков доступны в [GitHub Actions](https://github.com/denisptichnikov-droid/SAPFIR-RicciGuard/actions).

Проверено на Python 3.14 под Windows и Linux. В чистом виртуальном окружении из корня репозитория запустите

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -t . -v
python check_snapshot.py
```

Эта проверка использует сохранённые результаты. Чтобы заново рассчитать графы, разбиения, интервалы и рисунок, выполните в отдельной копии

```bash
python reproduce_v4.py --part partition
python check_snapshot.py
```

Для отдельной серии о разрешении конфликтов используется `python reproduce_v4.py --part hybrid`. Пересчёт перезаписывает соответствующие файлы в `results/`. Данные уже включены, после установки зависимостей сетевые запросы и ключи API не нужны. Для пересборки только сводок и графиков из JSONL достаточно `python multi_summary.py` и `python draw_curves.py`.

[Повторный запуск обоих экспериментов в Linux](https://github.com/denisptichnikov-droid/SAPFIR-RicciGuard/actions/runs/50012119921) · [Сверка 44 строк и 20 парных интервалов](https://github.com/denisptichnikov-droid/SAPFIR-RicciGuard/actions/runs/50013860879)
