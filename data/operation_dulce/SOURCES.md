# Microsoft GraphRAG · Operation Dulce

Использован [готовый индекс Microsoft](https://github.com/microsoft/graphrag/blob/9f837908c0cac04e3673f52db5f64800ac1cadb9/docs/data/operation_dulce/dataset.zip), Git blob SHA-1 `4697bd10bdc2ed2f2176d86b28d7f251888bc0bd`, таблицы `create_final_entities.parquet` и `create_final_relationships.parquet`. [Исходная повесть](https://github.com/microsoft/graphrag/blob/9f837908c0cac04e3673f52db5f64800ac1cadb9/docs/data/operation_dulce/Operation%20Dulce%20v2%201%201.md) — [сгенерированная ИИ научная фантастика](https://github.com/microsoft/graphrag/blob/9f837908c0cac04e3673f52db5f64800ac1cadb9/docs/examples_notebooks/inputs/operation%20dulce/ABOUT.md). Это реальный демонстрационный индекс GraphRAG. Достоверность его утверждений не размечена. Меньшая табличная версия для notebooks использует то же произведение, поэтому считать их разными корпусами нельзя.

В `entities.json` строки хранят human_readable_id, тип (1 PERSON, 2 GEO, 3 EVENT, 4 ORGANIZATION, 0 пустая строка) и ID фрагментов. В `relationships.json` строки хранят два номера вершин, вес и ID фрагментов. Сопоставление концов с именами сущностей точное. Единая нумерация 50 фрагментов с нуля задана лексикографическим порядком исходных строковых ID. В графе 89 сущностей, из них 61 без типа. Сущность № 82 не участвует в отношениях. Проекция по рёбрам содержит 88 вершин, 373 уникальные связи без петель, одну компоненту и 6 мостов. Веса от 1 до 25.

Для повторной проверки скачайте архив по ссылке выше, установите `pyarrow` и выполните из папки со скриптом `python project.py путь_к_архиву/dataset.zip --check`. Для чтения готовых JSON библиотека PyArrow не нужна.

## Лицензия источника

[Microsoft GraphRAG LICENSE](https://github.com/microsoft/graphrag/blob/9f837908c0cac04e3673f52db5f64800ac1cadb9/LICENSE)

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
