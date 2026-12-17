# RicciGuard · LaTeX для SAPFIR

[Открыть статью в PDF](RicciGuard_SAPFIR.pdf)

Англоязычный черновик по результатам v0.4.0. Сохранены десять разделов исходного шаблона SAPFIR AI Intensive. В поле автора указано название проекта. Перед подачей впишите согласованный состав команды и аффилиации в `main.tex`.

## Сборка

Для Overleaf упакуйте содержимое этой папки в ZIP так, чтобы `main.tex` лежал в корне архива. Загрузите ZIP как новый проект. Компилятор — **pdfLaTeX**, библиография — **BibTeX**. Для сборки все таблицы и рисунки уже включены в проект. Разрешение на запуск внешних команд не требуется.

Из этой папки локально можно выполнить

```bash
pdflatex -no-shell-escape -halt-on-error main.tex
bibtex main
pdflatex -no-shell-escape -halt-on-error main.tex
pdflatex -no-shell-escape -halt-on-error main.tex
```

После сборки проверьте `main.pdf`. При изменении статьи обновляйте `RicciGuard_SAPFIR.pdf` в этой папке вместе с исходниками. Для Overleaf готовый PDF можно исключить из ZIP. При использовании TeX Live установите пакеты для Latin Modern, TikZ, microtype, titlesec, fancyhdr и книжных таблиц.

## Редактирование

| Путь | Содержимое |
|---|---|
| `main.tex` | Название, авторы, аннотация, оформление и порядок разделов |
| `sections/` | Введение и данные, метод, результаты, обсуждение и ограничения |
| `references.bib` | Девять цитируемых публикаций с DOI или ссылками |
| `figures/comparison.tex` | Оформление двух панелей графика |
| `generated/` | Числа для двух таблиц и координаты кривых по CSV |

Из корня [репозитория](https://github.com/denisptichnikov-droid/SAPFIR-RicciGuard) команда `python paper_results.py --check` сверяет с CSV только содержимое `generated/`. Для обновления выполните `python paper_results.py`. Значения в тексте статьи проверяются отдельно. Полная выборка оценок, определения и ограничения приведены в [отчёте v0.4.0](https://github.com/denisptichnikov-droid/SAPFIR-RicciGuard/blob/57e2e832b114b6e90957f68c87e120e287c3b919/REPORT_v0.4.0.md).
