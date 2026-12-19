# Airbnb MLOps

Проект ML/DLOps.

Цель: прогнозирование стоимости аренды жилья Airbnb,
создание воспроизводимого ML-пайплайна и API для предсказаний.

## Источник данных

Inside Airbnb (https://insideairbnb.com/get-the-data/).

Подготовленные данные хранятся в Yandex Cloud Object Storage.

Bucket: `mlops26-course-bucket`
Key: `prepared/listings.csv`
Endpoint: `https://storage.yandexcloud.net`
Region: `ru-central1`

Данные загружаются напрямую из S3.
Локальная резервная копия: `data/listings.csv`.

## Структура проекта

| Файл | Описание |
|---|---|
| 01_read_data.ipynb | Чтение данных из S3 |
| 01_training.ipynb | Обучение и оценка модели |
| 02_pipeline.ipynb | Sklearn Pipeline и сохранение модели |
| train.py | Автоматическое обучение |
| api.py | API для предсказаний |
| Dockerfile.train | Docker-образ обучения |
| Dockerfile.api | Docker-образ API |
| compose.yaml | Совместный запуск контейнеров |
| requirements.txt | Зависимости проекта |

## Настройка окружения

Python 3.11, Conda, JupyterLab, Docker.

Клонирование репозитория:

```bash
git clone https://github.com/aleandandreeva/airbnb-mlops.git
cd airbnb-mlops
```

Создание окружения:

```bash
conda create -n mlops26 python=3.11
conda activate mlops26
pip install -r requirements.txt
pip install jupyterlab ipykernel
```

## Настройка доступа к S3

Создайте файл `.env` в корне проекта:

```text
AWS_ACCESS_KEY_ID=<your_access_key_id>
AWS_SECRET_ACCESS_KEY=<your_secret_access_key>
```

Файл `.env`, ключи доступа, CSV-файлы и обученная модель
исключены из Git.

## Чтение данных

Ноутбук `01_read_data.ipynb` реализует:

- чтение данных из S3
- обработку ошибок доступа и сети
- сохранение локальной копии
- чтение локальной копии при недоступности S3

## Обучение модели

Ноутбук `01_training.ipynb`.

Основные этапы:

- загрузка данных из S3 через boto3
- удаление дубликатов
- разделение train/test по listing_id (80/20)
- заполнение пропусков медианой
- кодирование категориальных признаков
- обучение RandomForestRegressor
- сравнение с базовым прогнозом

### Результаты

| Модель | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Baseline (median) | 149.55 | 426.09 | -0.0295 |
| Random Forest | 106.85 | 388.84 | 0.1426 |

Снижение MAE относительно baseline: 28.55%.

## Sklearn Pipeline

Ноутбук `02_pipeline.ipynb`.

Предобработка и модель объединены в единый sklearn Pipeline:

- ColumnTransformer
- SimpleImputer
- OneHotEncoder
- RandomForestRegressor

Обученный Pipeline сохраняется в `model.pkl` с помощью pickle.

Метрики совпадают с результатами первого ноутбука.

### Запуск

```bash
jupyter lab
```


## Автоматизация обучения в Docker

`train.py` автоматически загружает данные из S3,
выполняет предобработку, обучает модель и рассчитывает метрики.

Запуск только обучения:

```bash
docker compose up --build train
```

Модель сохраняется в общем Docker volume `model_data`
по пути `/models/model.pkl`.

Проверка модели:

```bash
docker compose run --rm --no-deps train ls -lh /models/
```

## FastAPI и Docker Compose

API загружает готовый Pipeline при запуске.
Повторное обучение внутри API не выполняется.

### Запуск всего проекта

После настройки файла `.env`:

```bash
docker compose up --build
```

Сначала запускается обучение.
После его успешного завершения автоматически запускается API.

Оба контейнера используют общий Docker volume.
API подключает модель в режиме только для чтения.

### Проверка состояния

```bash
docker compose ps -a
```

### Документация API

Swagger UI: http://localhost:8000/docs

Проверка:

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

### Результаты

- обучение в Docker завершилось с кодом 0
- модель сохранена
- API автоматически запустился после обучения
- POST /predict возвращает HTTP 200 и предсказание
- предсказания при локальном запуске и в Docker совпадают
- проверена обработка пропусков и неизвестных категорий

### Остановка контейнеров

```bash
docker compose down
```

Модель сохраняется в Docker volume после остановки контейнеров.

## ДЗ 2. Управление экспериментами с MLflow

Ноутбук: `03_mlflow.ipynb`.

### Установка зависимостей

pip install -r requirements-dev.txt

### Эксперименты

Проведены два эксперимента с Random Forest.
Данные разделены на Train, Validation и Test
без пересечения идентификаторов объявлений.

В MLflow сохраняются гиперпараметры, метрики
и обученные Pipeline.

Результаты на validation:

| Модель | n_estimators | min_samples_leaf | MAE | RMSE | R2 |
|---|---:|---:|---:|---:|---:|
| Random Forest v1 | 100 | 2 | 129.53 | 804.08 | -0.0176 |
| Random Forest v2 | 200 | 5 | 123.59 | 787.18 | 0.0248 |

Лучшая модель выбрана по MAE.
Проверено совпадение предсказаний после загрузки модели из MLflow.

Результаты на test:

| Модель | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Random Forest v1 | 108.76 | 406.59 | 0.0626 |
| Random Forest v2 | 105.94 | 390.38 | 0.1358 |

Метрики обеих выборок сохранены в MLflow.

Модель Random Forest v2 выбрана по MAE на validation.
На тестовой выборке MAE снизилась на 2.59%,
RMSE на 3.99%.

Статистическая значимость различий пока не оценивалась.

### Запуск MLflow UI

После выполнения ноутбука запустить:

mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5002

Доступен по адресу http://localhost:5002.

## ДЗ 2. Тестирование

Для тестирования используется pytest.

Код train.py разделён на отдельные функции загрузки,
подготовки данных, создания Pipeline и сохранения модели.

Тесты находятся в директории tests/.

| Файл | Проверки |
|---|---|
| conftest.py | Тестовые данные и фикстуры |
| test_data.py | Чтение и подготовка данных |
| test_pipeline.py | Преобразования и предсказания Pipeline |
| test_model.py | Сохранение и загрузка модели |
| test_api.py | Проверка FastAPI через TestClient |

Установка зависимостей:

    pip install -r requirements-dev.txt

Запуск тестов:

    python -m pytest -v

Используются небольшие искусственные данные и mock-объекты.
Для запуска тестов не нужны доступ к S3, секретные ключи,
готовая модель или работающий Docker.

Результат: 9 тестов успешно пройдены.

## ДЗ 2. CI — GitHub Actions

Автоматическое тестирование настроено в файле
.github/workflows/tests.yml.

Workflow запускается при push и pull_request.

Этапы:
- получение кода репозитория;
- настройка Python 3.11;
- установка зависимостей;
- запуск pytest.

Для выполнения CI не требуются Docker, доступ к S3,
секретные ключи или MLflow-сервер.

Результаты запусков доступны во вкладке Actions:
https://github.com/aleandandreeva/airbnb-mlops/actions

Первый запуск завершился успешно: все 9 тестов пройдены.

## ДЗ 2. Часть 4. Streamlit

Приложение app.py предназначено для анализа и сравнения
распределений предсказаний стоимости жилья Airbnb.

Функциональность:
- загрузка CSV с предсказаниями
- отображение количества объектов
- расчёт описательных статистик
- сравнение базовой и новой выборок
- гистограмма распределения предсказаний
- boxplot для сравнения разброса предсказаний
- переключение между полным и ограниченным диапазоном визуализации

### Запуск приложения

    pip install -r requirements-streamlit.txt
    streamlit run app.py

После запуска приложение доступно локально по адресу http://localhost:8501. Для работы приложения необходимо оставить Streamlit-сервер запущенным.

### Демонстрационные данные

В папке examples находятся два CSV-файла с предсказаниями
одной обученной модели:

- baseline_predictions.csv: данные за 21.03.2026;
- current_predictions.csv: данные за 17.09.2026.

Для запуска дашборда не требуется подключение к S3,
запуск API или повторное обучение модели.

### Результаты сравнения

| Показатель | Baseline | Current |
|---|---:|---:|
| Количество объектов | 5724 | 6621 |
| Среднее | 246.66 | 250.65 |
| Медиана | 185.42 | 187.79 |
| Стандартное отклонение | 355.59 | 355.81 |

Распределения предсказаний визуально близки.
Среднее значение увеличилось на 1.62%, медиана на 1.28%.

Для загрузки собственных CSV необходим столбец prediction.

Статистическая значимость изменений не проверялась.
Изменение распределения предсказаний само по себе
не свидетельствует об изменении качества модели.
