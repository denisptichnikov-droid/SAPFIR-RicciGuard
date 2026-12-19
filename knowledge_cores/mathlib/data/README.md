# Данные Mathlib (в репозиторий не положены: около 750 МБ)

Источник: открытый набор MathNetwork/MathlibGraph на Hugging Face (граф зависимостей Mathlib, коммит Mathlib 534cf0b, снимок 2026-02-02, Lean v4.28.0-rc1). Нужны файлы:
- `mathlib_edges.csv` – рёбра `source,target,is_explicit,is_simplifier` (8 436 366 строк);
- `metrics.csv` – свойства объявлений, в том числе `file_module`;
- `summary.json` – сводка набора (по желанию).

Положить их в эту папку и выполнить `python explore.py` из папки `mathlib/`. Скрипт собирает `data/explicit.pkl`: только явные рёбра (2 178 534), стрелка x -> y значит «x использует y». Все остальные скрипты читают `explicit.pkl`. Кэш потока `flow_*.json` создаётся сам.
