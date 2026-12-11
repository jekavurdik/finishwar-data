# finishwar-data
Data for finishwar.betio.pro — Russia–Ukraine war end forecast, updated every 4 hours.

- `data/` — данные сайта: `inputs.json` (входные данные), `forecast.json` и `history.json` (результат модели), `tr/<lang>.json` (переводы данных).
- `model/war_forecast.py` — Монте-Карло модель (1 000 000 траекторий, ~2 мин):
  `cd model && python3 war_forecast.py --inputs ../data/inputs.json --outdir ../data`
- `model/tr_tool.py` — переводы данных: `missing` / `merge` / `prune`.
- `ROUTINE.md` — текст регулярной задачи обновления.

Модель восстановлена 2026-12-11 (исходный скрипт был утрачен вместе с артефактом claude.ai).
