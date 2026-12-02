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
