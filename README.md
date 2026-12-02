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
