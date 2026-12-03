# Airbnb MLOps

Проект ML/DLOps.
НИУ ВШЭ, магистратура «Аналитика больших данных».

Данные: Inside Airbnb.

Цель: разработка воспроизводимого ML-пайплайна,
обучение модели на данных из S3 и развертывание API.

## Источник данных

Inside Airbnb (https://insideairbnb.com/get-the-data/).

Подготовленные данные хранятся в S3 (Yandex Cloud Object Storage).
Локальная резервная копия: data/listings.csv.

## Рабочее окружение

Python 3.11, Conda, JupyterLab.

Создание окружения:

    conda create -n mlops26 python=3.11
    conda activate mlops26

Установка библиотек:

    pip install pandas boto3 jupyterlab ipykernel

Запуск ноутбука:

    jupyter lab

## Часть 1

Ноутбук 01_read_data.ipynb реализует:
- чтение данных из S3;
- обработку ошибок доступа и сети;
- переход к локальной копии при недоступности S3.

Ключи доступа хранятся локально в secretkeys.py.
Ключи и CSV-файлы не включаются в Git.

## ДЗ 1. Обучение модели

Ноутбук: `01_training.ipynb`.

Цель: прогнозирование стоимости аренды жилья Airbnb.

### Этапы
- Загрузка данных из S3 через boto3
- Получение учётных данных из переменных окружения
- Очистка данных и удаление дубликатов
- Разделение train/test по listing_id (80/20)
- Заполнение пропусков медианой
- Кодирование категориальных признаков
- Обучение RandomForestRegressor
- Сравнение с базовым прогнозом

### Результаты

| Модель | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Baseline (median) | 149.55 | 426.09 | -0.0295 |
| Random Forest | 106.85 | 388.84 | 0.1426 |

Снижение MAE относительно baseline: 28.55%.

### Дополнительные зависимости

pip install numpy scikit-learn python-dotenv

### Настройка доступа к S3

 файл .env в корне проекта:

    AWS_ACCESS_KEY_ID=<your_access_key_id>
    AWS_SECRET_ACCESS_KEY=<your_secret_access_key>

Файл .env исключён из Git и не публикуется в репозитории.

## ДЗ 1. Sklearn Pipeline

Ноутбук: `02_pipeline.ipynb`.

### Реализация
- сolumnTransformer для предобработки признаков
- simpleImputer для заполнения пропусков медианой
- OneHotEncoder для категориальных признаков
- объединение предобработки и RandomForestRegressor
  в единый sklearn Pipeline
- обучение и оценка качества модели
- сохранение обученного Pipeline с помощью pickle
- загрузка модели и проверка совпадения предсказаний

### Результаты

| Метрика | Значение |
|---|---:|
| MAE | 106.85 |
| RMSE | 388.84 |
| R2 | 0.1426 |

Метрики совпадают.

Модель сохраняется в файл model.pkl.


Файл модели исключён из Git и создаётся
при выполнении ноутбука.

## ДЗ 1. Автоматизация обучения в Docker

### Файлы
- train.py — скрипт загрузки данных, обучения и сохранения модели.
- requirements.txt — зафиксированные версии библиотек.
- Dockerfile.train — Docker-образ для обучения.
- compose.yaml — конфигурация Docker Compose.
- .dockerignore — исключение секретов и лишних файлов.

### Запуск обучения

    docker compose up --build train

Для запуска необходим Docker и файл .env
с учётными данными S3.

Скрипт автоматически загружает данные из S3,
выполняет предобработку, обучает Pipeline,
рассчитывает метрики и сохраняет модель.

Модель сохраняется в именованном томе model_data
по пути /models/model.pkl.

### Проверка сохранённой модели

    docker compose ps -a
    docker compose run --rm --no-deps train ls -lh /models/

Обучение успешно проверено внутри Docker-контейнера.
Контейнер завершает работу с кодом 0.
Размер сохранённой модели — около 55 МБ.

## Часть 5. FastAPI и Docker Compose

Реализован REST API для предсказания стоимости жилья Airbnb.

### Компоненты

`api.py` - приложение FastAPI
 `Dockerfile.api` - Docker-образ сервиса предсказаний
`compose.yaml` - совместный запуск обучения и API
`model_data` -  общий Docker  для хранения модели

API загружает готовый sklearn Pipeline при запуске.

### Запуск общий

После настройки переменных окружения в файле `.env`:

```bash
docker compose up --build
```

Сначала запускается `train`, который загружает данные
из S3, обучает модель и сохраняет её в `/models/model.pkl`.

После успешного завершения обучения запускается сервис `api`.
Общий  подключается к API в режиме только для чтения.

### Проверка

```bash
docker compose ps -a
```

### Документация API

Swagger UI: http://localhost:8000/docs

Проверка сервиса:

```bash
curl http://localhost:8000/health
```

### Пример

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 51.5074,
    "longitude": -0.1278,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Пример ответа:

```json
{"prediction": 319.83800238095233}
```

### Результаты проверки

- обучение в Docker завершилось с кодом 0
- модель сохранена 
- API автоматически запустился после обучения
- POST /predict возвращает HTTP 200 и предсказание
- предсказания при локальном запуске и в Docker совпадают

### Остановка контейнеров

```bash
docker compose down
```

