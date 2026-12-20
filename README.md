# Курсовой проект по предмету ML/DLOps

## !! Для проверяющих

В самый последний момент заметил, что не тот файл данных подгружал, вместо **listings.csv** использовал **train.csv**. Подправил в следующих ветках это

- **feature/02-training**
- **feature/03-pipeline**

Эти правки в **main** с этих веток не заливал, залил отдельной веткой **fix/01-data**. 

## Задача

Для данного проекта в качестве основы была выбрана задача регрессии: необходимо разработать модель, способную оценивать стоимость ночи проживания в объявлениях Airbnb, расположенных в Лондоне.

## Данные 

Источником данных является файл: **s3://mlops26-course-bucket/prepared/listings.csv** (Расположен в Yandex Object Storage в регионе ru-central1)

Для работы с s3 из jupyter notebook нужно создать файл **secretkeys.py** со следующим содержимым

```python
KEY_ID = "..."
ACCESS_KEY = "..."
```

файл добавлен в **.gitignore**.

В [01_read_data.ipynb](./01_read_data.ipynb) в разделе **Проверка: объект не найден** есть команда для скачивания файла, в репозитории данные не хранятся. 

## Структура проекта

### Jupyter Notebooks
- **00_read_data.ipynb**: чтение данных из источника. Создание локальной копии.
- **01_training.ipynb**: обучение модели регрессии.
- **02_pipeline.ipynb**: пайплайн, сохранение модели локально. 
- **03_mlflow.ipynb**: подключение MLflow. 

### Сервисы
- **04_docker_batch/** - обучение модели
- **05_docker_api/** - FastAPI сервис
- **streamlit_app.py** - Streamlit приложение

### Тесты
- **test_data.py** - тест чтения/подготовки данных 
- **test_pipeline.py** - тест преобразований и количества предсказаний Pipeline
- **test_model_serialization.py** - тест сохранения/загрузки Pipeline с совпадением предсказаний
- **test_api.py** - тест POST /predict через FastAPI TestClient

## Работа с окружением

Для работы нужно создать виртуальное окружение и в нем установить зависимости из файла **requirements.txt**

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Команда для запуска JupyterLab в виртуальном окружении:

```sh
jupyter lab
```

Для запуска обучения в Docker нужно заполнить .env файл. Есть пример .env.example:

| Переменная | Пример значения | Описание |
|---|---|---|
| `S3_KEY_ID` | `super_secret_key` | Идентификатор ключа доступа к S3 |
| `S3_ACCESS_KEY` | `super_secret_key` | Секретный ключ доступа к S3 |
| `S3_REGION` | `ru-central1` | Регион Object Storage |
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` | URL эндпоинта Object Storage |
| `S3_BUCKET` | `bucket` | Имя S3-бакета |
| `S3_KEY` | `data/train.csv` | Путь к CSV-файлу внутри бакета |

Команда для запуска обучения в Docker и поднятия FastAPI сервиса:

```sh
docker compose up
```

При необходимости используйте sudo:

```sh
sudo docker compose up
```

Пример запроса для проверки работы сервиса

```sh
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "latitude": 51.37786,
    "longitude": -0.08678,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 1.0,
    "neighbourhood_cleansed": "Croydon",
    "property_type": "Private room in home",
    "room_type": "Private room"
  }'

```

Для запуска Streamlit приложения

```sh
streamlit run streamlit_app.py
```