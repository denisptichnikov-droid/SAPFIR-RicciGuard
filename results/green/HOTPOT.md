# Перенос на 83 вопроса HotpotQA из списка Microsoft GraphRAG

[Результаты по всем методам](hotpot.csv) · [Протокол расчёта](../../green_hotpot.py) · [Реализация баллов](../../green_guard.py) · [Тесты](../../tests/test_green_hotpot.py)

**Ограничение.** В этом опыте реальные вопросы и опорные документы задают задачу. Графы сходства документов построены в RicciGuard. Microsoft предоставила список ID для отбора. Мы используем подмножество прежней выборки HotpotQA, поэтому это дополнительная проверка на другой структуре данных. Полный процесс индексации GraphRAG, тексты подмен, сводки и ответы языковой модели здесь не оценивались.

## Данные и постановка

Точное пересечение 106 [локальных графов](../../data/hotpot/graphs.json) и 5 491 уникального идентификатора из [HotPotQA Filtered Questions.csv](https://github.com/microsoft/graphrag-benchmarking-datasets/blob/bc187ace7ccc2c942155f1160a892a3ccb257179/data/HotPotQA%20Filtered%20Questions.csv) содержит [83 ID](../../data/ms_hotpot/ids.txt). Проверена ревизия `bc187ace7ccc2c942155f1160a892a3ccb257179`, Git SHA-1 исходного файла `4fec2a9486fb3384a4a49f1c55b8f922102a6e03`.

Для каждого вопроса дано 10 кандидатов и две опорные статьи. У каждой статьи выбраны два ближайших соседа с положительным косинусным сходством по TF-IDF первых 192 нормализованных символов. Сохранены равенства на границе и объединены направления. Полные [условия отбора и построения](../../data/hotpot/SOURCES.md) описывают ограничения текстовых окон и первых 200 вопросов исходной выборки.

Выбрана первая из двух опор в исходном отсортированном массиве позиций. Перед расчётом перемешиваем номера вершин с seed, равным 8000 плюс нулевой индекс вопроса среди исходных 106. По очереди добавляем одно отсутствующее ребро от этой опоры к каждому доступному отвлекающему документу. Между опытами восстанавливаем граф. Все методы получают один и тот же изменённый граф без разметки. Обозначение типа вопроса `bridge` в HotpotQA не определяет, будет ли добавленная связь мостом в графе.

| Сценарий | Вопросов | Вставок | Вопросов с исходно связанными опорами | Вставок при связанных опорах |
|---|---:|---:|---:|---:|
| Все | 83 | 481 | 75 | 431 |
| В разных компонентах, образуется мост | 21 | 77 | 15 | 38 |
| Между двумя компонентами размера ≥ 2 | 9 | 42 | 6 | 28 |
| Хотя бы один конец был изолирован | 13 | 35 | 9 | 10 |
| Внутри одной компоненты | 77 | 404 | 73 | 393 |

Один вопрос может участвовать в нескольких сценариях. Для каждой строки сначала усредняем оценки по вставкам в рамках одного вопроса, затем по вопросам с хотя бы одной подходящей вставкой. По этой причине сводный процент нельзя получить взвешиванием процентов подгрупп по числу вставок.

## Ранжирование и разбиение

**Первое место** — вероятность выбрать добавленное ребро при проверке одного ребра из всего изменённого графа. Если максимум делят несколько рёбер, каждому засчитываем обратное число претендентов. Строки для мостов также используют ранжирование по всем рёбрам. **Совместный успех** требует, чтобы после разбиения опорные документы остались вместе, а отвлекающий документ оказался в другой группе. Для каждого графа число групп назначает Leiden. Остальные методы используют `ricciguard.cut` с тем же числом групп. В разрезе равные оценки разрешаются по перемешанным ID. У Leiden отсутствует балл для отдельного ребра.

В таблице R обозначает $1-\kappa_{16}$, E — долю потерянной взаимной информации Реньи, G — потерю отклика между двумя областями за вычетом концов ребра. Сочетания букв обозначают средние ранги со стабильными равными весами. Для поля выбрано $\mu=1$.

| Метод | Первое место, все | Первое место, мосты | Первое место, остальные | Совместный успех, все |
|---|---:|---:|---:|---:|
| Leiden | — | — | — | 25,99% |
| Признак моста | 15,31% | 75,16% | 5,14% | 17,87% |
| Посредничество | 23,21% | 46,43% | 16,28% | 20,12% |
| R | 23,89% | 36,90% | 19,00% | 20,87% |
| E | 14,30% | 75,16% | 3,71% | 11,41% |
| E с переносом мостов в конец | 3,59% | 0,00% | 3,93% | 4,93% |
| G | 23,63% | 36,90% | 18,68% | 23,19% |
| RE | 18,48% | 43,15% | 10,35% | 19,29% |
| RG | 23,84% | 36,90% | 18,92% | 24,90% |
| EG | 15,39% | 37,10% | 8,60% | 20,69% |
| REG | 22,51% | 36,90% | 16,53% | 23,45% |
| RE с изменением следа функции Грина | 14,37% | 46,31% | 5,32% | 15,64% |
| RG с отрицательной корреляцией после удаления | 23,85% | 36,90% | 18,98% | 24,11% |

**Что дал третий признак.** По сравнению с RE добавление G изменило вероятность первого места на +4,04 п.п. с парным 95%-м интервалом от −0,24 до +8,42 п.п. По совместному успеху разность +4,16 п.п. с интервалом от +0,79 до +7,99 п.п. В сравнении REG с Leiden по совместному успеху разность −2,54 п.п. с интервалом от −6,76 до +1,87 п.п. В этом опыте тройная комбинация не превзошла более простую RG ни по первому месту, ни по совместному успеху.

**Два типа мостов.** Между компонентами минимум по две вершины вероятность первого места у REG составила 88,89% по девяти вопросам. Такой же процент у R и посредничества. Когда вставка присоединяет изолированную вершину, у REG 0% по 13 вопросам. У такого ребра отсутствует перенос между удалёнными областями после исключения самих концов. E на каждом мосту равняется единице, поэтому высокую долю первых мест на мостах полностью воспроизводит индикатор моста. Правило переноса мостов в конец не нашло ни одной такой вставки на первом месте.

**Достижимость.** Если две опоры лежат в разных компонентах до вставки, совместный успех невозможен для связных сообществ. Любой появившийся путь между опорами обязан пройти через добавленное ребро, которое требуется отсечь. Таковы 39 из 77 случаев вставки моста. Дополнительная колонка `reachable_joint_pct` ограничивается вопросами, где путь между опорами существовал заранее. В этой подвыборке для всех сценариев совместный успех равен 25,95% у REG и 28,76% у Leiden.

95%-е интервалы получены из 10 000 парных бутстрэп-выборок целых вопросов с seed 41312. Интервалы описательные, без поправки на множественные сравнения. Отдельные вставки одного вопроса нельзя считать независимыми наблюдениями.

## Воспроизведение

Из корня репозитория после установки пакетов из `requirements.txt` выполните

```bash
python data/hotpot/build.py --check
python green_hotpot.py
python -m unittest -v tests.test_green_hotpot
```

Вторая команда перезаписывает только `results/green/hotpot.csv`. Для сверки списка вопросов доступен необязательный параметр `python green_hotpot.py --verify-source "HotPotQA Filtered Questions.csv"` с [исходным CSV](https://raw.githubusercontent.com/microsoft/graphrag-benchmarking-datasets/bc187ace7ccc2c942155f1160a892a3ccb257179/data/HotPotQA%20Filtered%20Questions.csv) без изменений.

## Атрибуция

- Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William Cohen, Ruslan Salakhutdinov, Christopher D. Manning. [HotpotQA, EMNLP 2018](https://aclanthology.org/D18-1259/). Производный перечень идентификаторов HotpotQA распространяется на условиях [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Изменение состоит в отборе общих ID. Контент документов и тексты вопросов не включены.
- [Microsoft GraphRAG Benchmark Datasets](https://github.com/microsoft/graphrag-benchmarking-datasets/tree/bc187ace7ccc2c942155f1160a892a3ccb257179), [описание источников](https://github.com/microsoft/graphrag-benchmarking-datasets/blob/bc187ace7ccc2c942155f1160a892a3ccb257179/NOTICE.md), [лицензия репозитория](https://github.com/microsoft/graphrag-benchmarking-datasets/blob/bc187ace7ccc2c942155f1160a892a3ccb257179/LICENSE). Условия HotpotQA указаны отдельно в описании источников. Ниже приведён полный текст лицензии репозитория Microsoft.

```text
# Community Data License Agreement - Permissive - Version 2.0

This is the Community Data License Agreement - Permissive, Version 2.0 (the "agreement"). Data Provider(s) and Data Recipient(s) agree as follows:

## 1. Provision of the Data

1.1. A Data Recipient may use, modify, and share the Data made available by Data Provider(s) under this agreement if that Data Recipient follows the terms of this agreement.

1.2. This agreement does not impose any restriction on a Data Recipient's use, modification, or sharing of any portions of the Data that are in the public domain or that may be used, modified, or shared under any other legal exception or limitation.

## 2. Conditions for Sharing Data

2.1. A Data Recipient may share Data, with or without modifications, so long as the Data Recipient makes available the text of this agreement with the shared Data.

## 3. No Restrictions on Results

3.1. This agreement does not impose any restriction or obligations with respect to the use, modification, or sharing of Results.

## 4. No Warranty; Limitation of Liability

4.1. All Data Recipients receive the Data subject to the following terms:

THE DATA IS PROVIDED ON AN "AS IS" BASIS, WITHOUT REPRESENTATIONS, WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED INCLUDING, WITHOUT LIMITATION, ANY WARRANTIES OR CONDITIONS OF TITLE, NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.

NO DATA PROVIDER SHALL HAVE ANY LIABILITY FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING WITHOUT LIMITATION LOST PROFITS), HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE DATA OR RESULTS, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

## 5. Definitions

5.1. "Data" means the material received by a Data Recipient under this agreement.

5.2. "Data Provider" means any person who is the source of Data provided under this agreement and in reliance on a Data Recipient's agreement to its terms.

5.3. "Data Recipient" means any person who receives Data directly or indirectly from a Data Provider and agrees to the terms of this agreement.

5.4. "Results" means any outcome obtained by computational analysis of Data, including for example machine learning models and models' insights.
```
