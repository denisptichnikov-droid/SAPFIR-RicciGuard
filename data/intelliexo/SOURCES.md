# Пять графов LightRAG из NVIDIA IntelliExo

В [IntelliExo AI Advisor Panel](https://github.com/NVIDIA/nvaitc-aps-project-demos/tree/00ada80e061c8dc52bde21f03c19bc48b66acce6/projects/intelliexo-ai-advisor-panel) команда NVIDIA NVAITC APS опубликовала готовые индексы LightRAG для отдельных тематических коллекций. Авторы проекта — Ethan Wei, Darren Tan, Aik Beng Ng и Simon See. Здесь воспроизводится числовая структура пяти файлов `graph_chunk_entity_relation.graphml` из [каталога data](https://github.com/NVIDIA/nvaitc-aps-project-demos/tree/00ada80e061c8dc52bde21f03c19bc48b66acce6/projects/intelliexo-ai-advisor-panel/data) ревизии [00ada80e](https://github.com/NVIDIA/nvaitc-aps-project-demos/commit/00ada80e061c8dc52bde21f03c19bc48b66acce6). Это демонстрационные индексы приложения с собственным вариантом LightRAG. Ни создание графов, ни генерация ответов заново не выполнялись.

Содержимое коллекции ниже указано по файлам в соответствующем каталоге. Графы содержат автоматически извлечённые связи, для которых нет разметки истинности. Включение конкретного файла целиком в индекс отдельно не проверялось.

| Код | Коллекция и исходные материалы в каталоге | Вершин всего | С рёбрами | Рёбер | Компонент без изолятов | Мостов | ID фрагментов |
|---|---|---:|---:|---:|---:|---:|---:|
| einstein | [Albert Einstein](https://github.com/NVIDIA/nvaitc-aps-project-demos/tree/00ada80e061c8dc52bde21f03c19bc48b66acce6/projects/intelliexo-ai-advisor-panel/data/Albert%20Einstein), биография и интервью | 442 | 276 | 276 | 29 | 194 | 38 |
| confucius | [Confucius](https://github.com/NVIDIA/nvaitc-aps-project-demos/tree/00ada80e061c8dc52bde21f03c19bc48b66acce6/projects/intelliexo-ai-advisor-panel/data/Confucius), «Лунь юй» и «Дао дэ цзин» | 1 085 | 446 | 508 | 28 | 319 | 127 |
| kahneman | [Daniel Kahneman](https://github.com/NVIDIA/nvaitc-aps-project-demos/tree/00ada80e061c8dc52bde21f03c19bc48b66acce6/projects/intelliexo-ai-advisor-panel/data/Daniel%20Kahneman), стенограмма беседы об интуиции | 83 | 34 | 31 | 6 | 23 | 7 |
| yang | [Jimmy O Yang](https://github.com/NVIDIA/nvaitc-aps-project-demos/tree/00ada80e061c8dc52bde21f03c19bc48b66acce6/projects/intelliexo-ai-advisor-panel/data/Jimmy%20O%20Yang), выступление и два интервью | 648 | 403 | 412 | 43 | 298 | 63 |
| lee | [Lee Kuan Yew](https://github.com/NVIDIA/nvaitc-aps-project-demos/tree/00ada80e061c8dc52bde21f03c19bc48b66acce6/projects/intelliexo-ai-advisor-panel/data/Lee%20Kuan%20Yew), две стенограммы | 200 | 84 | 85 | 7 | 65 | 15 |

## Что сохранено

- `entities.json` содержит записи `[id, тип, список фрагментов]` для всех вершин, включая изолированные. Идентификаторы вершин идут от нуля в порядке GraphML, типы — с единицы в порядке первого появления. Один и тот же номер типа в разных графах может означать разные типы.
- `relationships.json` содержит записи `[u, v, вес, список фрагментов]` в порядке GraphML. Графы неориентированные, петель и кратных рёбер нет. Приведение весов к единице выполняется отдельно, если оно предусмотрено экспериментом.
- Фрагменты пронумерованы внутри каждого графа с нуля по первому появлению в поле `source_id` сначала у вершин, затем у рёбер. Для каждой записи сохраняется отсортированное множество номеров. Тексты, названия сущностей, эмбеддинги и ответы LLM исключены.
- Сохранено точное соответствие исходных ID. Варианты написания имени и возможные псевдонимы не объединялись. В одном графе разные ID могут представлять одно и то же понятие.

## Насколько выборки независимы

Пять файлов имеют разные Git blob SHA и неизоморфные графы, в том числе после удаления изолятов. Во всех десяти попарных сравнениях пересечения множеств исходных ID фрагментов пусты. Ни одна пара коллекций не имеет общего неориентированного ребра при точном сравнении исходных названий концов. Общие названия вершин встречаются, от 0 до 11 на пару.

Из этого нельзя заключить статистическую независимость данных. Все пять графов построены в одном проекте, общие алгоритмы извлечения могут создавать сходные ошибки. Возможны перефразировки и перекрытие тем. Это пять проверок переноса между коллекциями одной реализации LightRAG. При оценке переноса между архитектурами их следует группировать вместе. Крошечные графы kahneman и lee особенно чувствительны к округлению бюджета и выбору вставок.

## Сверка

[project.py](project.py) сверяет Git blob SHA-1 каждого оригинала перед чтением XML. При наличии доступа к GitHub можно выполнить из корня RicciGuard

```bash
python data/intelliexo/project.py --check
```

Для локальной копии репозитория NVIDIA на указанной ревизии добавьте `--root /path/to/nvaitc-aps-project-demos`. Для проверки хеша нужны неизменённые байты, в том числе исходные переводы строк. Без флага `--check` скрипт восстанавливает только десять JSON в подкаталогах проекции.

## Атрибуция

Изменения относительно оригинала — замена строк на локальные числа, исключение текстовых полей и преобразование GraphML в JSON. В закреплённой ревизии исходники и файл [LICENSE](https://github.com/NVIDIA/nvaitc-aps-project-demos/blob/00ada80e061c8dc52bde21f03c19bc48b66acce6/LICENSE) опубликованы под MIT. Лицензия корня проекта в более поздних ревизиях [изменилась](https://github.com/NVIDIA/nvaitc-aps-project-demos/commit/795e6b1aa4b0238128b8098529286ac04bf7c2c0). Права на исходные интервью, книги и стенограммы отдельно не устанавливались. Они сюда не включены.

```text
MIT License

Copyright (c) 2024 NVIDIA Corporation and Contributors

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
SOFTWARE.
```
