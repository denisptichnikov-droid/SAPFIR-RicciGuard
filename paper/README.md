# RicciGuard · LaTeX для SAPFIR

## Вариант 4. Разбиение графа и выбор пути при ответе

[Статья PDF](RicciGuard_TwoStages.pdf) · [Исходник LaTeX](RicciGuard_TwoStages.tex) · [Слайды](../presentation/RicciGuard_TwoStages.pdf) · [Речь](../presentation/talks/two_stages_talk.txt) · [Сравнение четырёх версий](../review/README.md)

Пять страниц на английском. Для этой версии в Overleaf выберите `RicciGuard_TwoStages.tex` и pdfLaTeX. В каталоге `paper/` выполните pdfLaTeX, BibTeX, затем ещё два прохода pdfLaTeX. Все команды есть в [разделе воспроизведения](../review/README.md#6-как-воспроизвести). Из корня репозитория запустите `python review/check_release.py`. Текст порогового варианта Антона сохранён в [main.tex](main.tex).

## Альтернативная статья для защиты

[Статья о фильтре перед Leiden](RicciGuard_Surgery_Paper.pdf) · [Исходник](RicciGuard_Surgery_Paper.tex) · [Слайды](../presentation/RicciGuard_Surgery.pdf) · [Сравнение вариантов](../presentation/COMPARE.md)

Четыре страницы на английском. В разделе 4 выведено тождество для совместных успехов. В таблицах 1 и 2 проверены обычный Leiden, прямой разрез при числе групп гибрида, случайный фильтр и полная вариация. Таблица 3 показывает результаты на графе Microsoft. Авторы обозначены как RicciGuard team, Table 8. Состав команды указан на слайдах.

Из корня проекта `python surgery_tables.py --check` сверяет три таблицы и диаграмму с данными, а `python surgery_tables.py` обновляет их. Для Overleaf выберите основным файлом `RicciGuard_Surgery_Paper.tex` и компилятор pdfLaTeX. Локальная сборка из каталога `paper/` выполняется так

```bash
pdflatex -no-shell-escape -halt-on-error RicciGuard_Surgery_Paper.tex
bibtex RicciGuard_Surgery_Paper
pdflatex -no-shell-escape -halt-on-error RicciGuard_Surgery_Paper.tex
pdflatex -no-shell-escape -halt-on-error RicciGuard_Surgery_Paper.tex
```

## Основная статья: пороговый гибрид при ответе (v0.5)

[Открыть статью в PDF](RicciGuard_SAPFIR.pdf)

Статья на английском. Версия v0.5 (черновик): пороговый гибрид при ответе. Индекс Leiden не меняется, рядом с каждым фактом хранится длина ребра после потока Риччи. В локальном поиске порог на длину пути поднимается до первого достижимого ответа, при ничьей система воздерживается. Сохранены десять разделов шаблона SAPFIR AI Intensive. Предыдущая версия по v0.4.0 («пределы разрезов графа») есть в истории git.

## Научный вклад

Без фильтра на каждый атакованный вопрос находятся два ответа, угадывание даёт 50 % верных и полезность U₁ = 0. На пяти графах из шести порог по потоку отвечает верно на 56–85 % атакованных вопросов, U₁ от +11 до +69 п. п. При поиске только внутри сообществ Leiden верных ответов 5–45 %, и Leiden теряет 37–52 % ответов на чистом графе четырёх графов. На Nobel порог близок к угадыванию, на HeldWiki (единственная отложенная выборка) выигрыша нет. Ответы на чистые однозначные вопросы правило не меняет по построению. Лучшая оценка ребра зависит от графа: на географии κ₁₆, на остальных вторичная оценка по первому ребру потока. На 2Wiki простое правило по числу субъектов не хуже. Для вопросов-списков режим нужно выключать.

Таблицы 1–3 собираются скриптом `threshold_tables.py` из `results/surgery/`. Исходный эксперимент: `SURGERY_PROTOCOL.md`, `SURGERY_MATH.md`, `query_benchmark.py`.

## Сборка

Компилятор — **LuaLaTeX**, библиография — **BibTeX**. Преамбула: `mathtools` первым, `babel` с опциями `russian,main=english`, `fontsetup` с опцией `default` (New Computer Modern). Для Overleaf упакуйте содержимое папки в ZIP с `main.tex` в корне и выберите LuaLaTeX.

```bash
lualatex -no-shell-escape -halt-on-error main.tex
bibtex main
lualatex -no-shell-escape -halt-on-error main.tex
lualatex -no-shell-escape -halt-on-error main.tex
```

Опубликованный `RicciGuard_SAPFIR.pdf` собран XeLaTeX с теми же шрифтами, потому что на машине сборки нет luaotfload. Преамбула совместима с обоими движками. Таблицы пересобираются из корня репозитория командой `python paper/threshold_tables.py`.

## Редактирование

| Путь | Содержимое |
|---|---|
| `main.tex` | Название, авторы, аннотация, оформление и порядок разделов |
| `sections/` | Введение и данные, метод, результаты, обсуждение и ограничения |
| `references.bib` | Список литературы с DOI или ссылками |
| `figures/comparison.tex` | Оформление двух панелей графика |
| `generated/` | Таблицы `threshold_*.tex` (v0.5) и прежние таблицы и кривые v0.4.0 |
| `threshold_tables.py` | Сборка таблиц 1–3 из `results/surgery/` |

## Проверка чисел

Из корня репозитория выполните

```bash
python -m pip install -r requirements.txt
python paper_results.py --check
```

Команда сверяет файлы `generated/` с [результатами v0.4.0](../results/multiscale/). Для таблицы 3 пересчитывает парную разность по 16 сериям и 95%-й интервал по 10 000 бутстрэп-выборок. Обновить таблицы и график можно командой `python paper_results.py`. Числа в основном тексте проверяются отдельно.

- [Отчёт v0.4.0](../REPORT_v0.4.0.md) и [разбор предфильтра](../review_v04/README.md)
- [Контроль с полной вариацией и случайным порядком на Geo](../ablation_real/results/ci_geo.txt) и [на 2Wiki](../ablation_real/results/ci_twowiki.txt)
- [Обсуждение следующего эксперимента](https://github.com/denisptichnikov-droid/SAPFIR-RicciGuard/pull/1#issuecomment-7802313955)
