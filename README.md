# F1 results analysis

Анализ результатов Формулы-1 по данным Ergast API: старт vs финиш, надёжность, рейтинги пилотов и команд, доминирование, страны, одна трасса, кластеризация пилотов и модель прогноза подиума по стартовой позиции.

## Запуск

pip install -r requirements.txt
python 01_collect.py      # скачать сырые JSON (нужен интернет)
python 02_build_csv.py    # собрать data/results.csv
python 03_analyze.py      # графики в charts/, отчёт в report.txt

01_collect.py можно не запускать, если data/results.csv уже лежит в репозитории.

## Структура

config.py           пути и параметры API
01_collect.py       загрузка JSON с ретраями и паузой
02_build_csv.py     сборка results.csv из JSON
03_analyze.py       анализ, графики, report.txt
requirements.txt    зависимости
data/results.csv    очищенные данные
charts/*.png        графики
report.txt          текстовый отчёт

## Настройки

В 03_analyze.py в блоке «настройки»:

- CIRCUIT — circuit_id для раздела 6 (по умолчанию monza)
- MIN_RACES — минимум гонок у пилота для кластеризации
- N_CLUSTERS — число кластеров KMeans
- LAST_SEASON — ограничить анализ последним сезоном

## Результаты

- report.txt — все числа и выводы по разделам
- charts/01_start_vs_finish.png … charts/07_clusters.png
- data/statuses_mapping.csv — как статусы сведены в группы
- data/dominance_by_season.csv — доля побед лучшей команды по сезонам
- data/drivers_clusters.csv — кластеры пилотов