# Детекция бабочек на фотографиях

Финальный проект команды 29. Мы собрали и проверили разметку 400 фотографий iNaturalist, сравнили три готовые модели детекции взрослых дневных и ночных бабочек и подготовили JSONL для Контеста.

## Результаты

Каждую из трёх моделей запустили на одном и том же golden set из **400 фото, 399 рамок и 108 кадров без бабочек**. Веса использовались без дообучения. Основная метрика — F1 при IoU ≥ 0,5. Время ниже измерено в Colab на **NVIDIA L4** и включает обработку набора без скачивания данных и загрузки весов.

| Конфигурация | F1 при IoU 0,5 | F1 при IoU 0,75 | Время |
|---|---:|---:|---:|
| Qwen3-VL-2B-Instruct | 0,811 | 0,679 | 12:26 |
| Grounding DINO tiny | 0,684 | 0,574 | 3:04 |
| OWLv2 base-patch16-ensemble | 0,528 | 0,324 | 4:15 |
| OWLv2, порог 0,20 | 0,683 | 0,431 | те же кандидаты |

Повышение порога OWLv2 с 0,10 до 0,20 уменьшило число лишних рамок с 586 до 224 и увеличило число пропусков с 46 до 76. Для Контеста выбрали Qwen. Пять обрывов JSON в её базовом прогоне учтены как технические ошибки. Автоматический разбор оборванных ответов Qwen поднял её F1 на golden set до **0,854**. Тот же код обработал один оборванный ответ на экзаменационном наборе. Готовый файл содержит 400 уникальных ID, 322 рамки, 109 пустых кадров и ноль технических ошибок.

[Отчёт с примерами](results/l4/analysis/report.html) · [Лидерборд](results/l4/analysis/leaderboard.csv) · [Дополнительные эксперименты](results/l4/analysis/ablations.json) · [Журнал восстановления JSON](results/l4/repetition_recovery.json) · [Проверка посылки](results/l4/submission_verification.json)

## Структура

| Путь | Содержимое |
|---|---|
| [butterfly/](butterfly/) | CLI, модели, загрузка, инференс, метрики и генерация посылки |
| [configs/](configs/) | Промпты, ревизии весов, предобработка, пороги, NMS и гипотезы |
| [notebooks/](notebooks/) | Самодостаточный Colab, переносимый сценарий выполненного прогона и обычный профиль |
| [data/golden_set.csv](data/golden_set.csv) | Финальные рамки, идентификаторы и URL фотографий |
| [data/annotation/](data/annotation/) | Первичные ответы, голоса review и журнал изменений рамок |
| [data/contest/](data/contest/) | Отдельный экзаменационный манифест и шаблон ответа |
| [results/l4/](results/l4/) | Кандидаты и журналы инференса, предсказания всех конфигураций, метрики и проверенный JSONL |
| [docs/](docs/) | Датасет, настройки и расходы разметки, материалы участников и [презентация](docs/defense.pptx) |

Фотографии скачиваются по URL из манифестов. Команда отбирала iNaturalist-фото с лицензией CC0. [Описание выборки](docs/butterfly_aggregation.md) содержит квоты и примеры. Golden set использует нормализованные `left, top, width, height`. Явное `[]` означает кадр без целевого объекта. Экзаменационный набор хранится отдельно и не пересекается по ID с эталоном.

## Воспроизвести результаты без GPU

На Linux или macOS с Python 3.12. Пересчёт читает сохранённые результаты, поэтому веса и сеть ему не нужны. Команды создают отдельную директорию в `work/`.

```bash
mkdir -p work
replay_dir="$(mktemp -d work/replay.XXXXXX)"
cp -R results/l4/. "$replay_dir/"
python3 -m butterfly --work "$replay_dir" --config configs/a100.json prepare --kind gold --input data/golden_set.csv
python3 -m butterfly --work "$replay_dir" --config configs/a100.json analyze
python3 -m butterfly --work "$replay_dir" --config configs/a100.json prepare --kind exam --input data/contest/dataset.jsonl
python3 recover_qwen_repetition.py "$replay_dir"
python3 -m butterfly --work "$replay_dir" --config configs/a100.json validate-submission --input "$replay_dir/submission.jsonl"
```

`analyze` заново строит пары рамок и считает метрики. F1 получается из суммарных TP, FP и FN по всем кадрам. Разбор обрывов использует уже записанные моделью полные координаты и требует повторяющегося цикла в сыром ответе. Историю технических ошибок сохраняет [журнал](results/l4/repetition_recovery.json). Исходный HTML с изображениями примеров сохранён в `results/l4/analysis/`.

## Запустить модели заново

**Colab с NVIDIA GPU.** Откройте [butterfly_a100.ipynb](notebooks/butterfly_a100.ipynb), включите GPU и запустите ячейки по порядку. Код и golden set встроены. Для экзамена загрузите [dataset.jsonl](data/contest/dataset.jsonl) и укажите путь в `EXAM_PATH` или загрузите файл в отдельной ячейке после сравнения. Рабочая копия сохраняется на Google Drive в `MyDrive/butterfly_final_a100`.

[Сценарий выполненного прогона](notebooks/colab_executed.ipynb) использует ZIP с проектом. [Обычный профиль](notebooks/run_colab.ipynb) принимает тот же архив. Его можно собрать из локального коммита:

```bash
mkdir -p work
git archive --format=zip --prefix=final_project/ --output=work/final_project_github.zip HEAD \
  butterfly configs data/golden_set.csv requirements.txt tests recover_qwen_repetition.py
```

**Локально на Linux с NVIDIA GPU.** Код запускается из корня репозитория. [Версии зависимостей](requirements.txt) зафиксированы. [Окружение исторического прогона](results/l4/raw/gold/qwen/run.json) сохранено вместе с настройками модели.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

python -m butterfly --work work/gpu --config configs/a100.json prepare --kind gold --input data/golden_set.csv
python -m butterfly --work work/gpu --config configs/a100.json download --kind gold --workers 16 --allow-errors
python -m butterfly --work work/gpu --config configs/a100.json pilot --device cuda --limit 12
python -m butterfly --work work/gpu --config configs/a100.json run --device cuda
```

Пилот измеряет совместимость и время на 12 фото. Полный прогон дополняет кеш до 400 фото на модель. Пять дополнительных вариантов считаются по сохранённым кандидатам. При изменении конфига или кода используйте новый рабочий каталог. Суммарное время с загрузкой весов и данных зависит от GPU и сети. Время отдельных прогонов и параметры окружения находятся в `results/l4/`.

После сравнения подготовьте экзаменационный набор и сгенерируйте файл:

```bash
python -m butterfly --work work/gpu --config configs/a100.json prepare --kind exam --input data/contest/dataset.jsonl
python -m butterfly --work work/gpu --config configs/a100.json download --kind exam --workers 16
python -m butterfly --work work/gpu --config configs/a100.json submit --device cuda
```

Если выбран Qwen и `submit` оставил ошибки парсинга циклических обрывов в `work/gpu/exam_predictions_with_errors.jsonl`, выполните `python recover_qwen_repetition.py work/gpu`. Для остальных сбоев устраните техническую причину и повторите `submit`. Итоговый файл проверяется командой:

```bash
python -m butterfly --work work/gpu --config configs/a100.json validate-submission --input work/gpu/submission.jsonl
```

Команда сохраняет файл локально. Для сдачи капитан загружает [проверенный JSONL](results/l4/submission.jsonl) [в Контест](https://contest.yandex.ru/contest/103082) и выбирает компилятор `(make) python-handbook`.

## Разметка и вклад команды

- Аня Л. — состав выборки, сбор фото и проверка ссылок. [Датасет](docs/butterfly_aggregation.md)
- Аня П. — интерфейс, инструкция, экзамен, пилот и полная первичная разметка. [Итоги этапа](docs/primary-annotation-results.docx)
- Омар — отдельное review, экзамен и допуск, контроль, агрегация голосов. [Отчёт по review](docs/my_contribution_defense.md)
- Артём — исправления и golden set. [Разбор эталона](docs/golden_set.md)
- Никита — прогоны, метрики, эксперименты и файл для Контеста. [Журнал прогона и результаты](results/l4/)
- Вся команда — материалы для защиты. [Презентация](docs/defense.pptx)

[Инструкции, настройки, выгрузки и расходы](docs/annotation.md) описывают оба этапа разметки. Первичная разметка стоила 390,88 ₽ с комиссией. Верхняя смета review — 311,92 ₽ с комиссией. Сумма двух этапов — до 702,80 ₽ при лимите 850 ₽. Локальные оригиналы выгрузки review и выполненного ноутбука сохранены в `local_sources/`.
