# Курсовой проект по предмету ML/DLOps

## Задача

Для данного проекта в качестве основы была выбрана задача регрессии: необходимо разработать модель, способную оценивать стоимость ночи проживания в объявлениях Airbnb, расположенных в Лондоне.

## Данные 

Источником данных является файл: **s3://mlops26-course-bucket/prepared/train.csv** (Расположен в Yandex Object Storage в регионе ru-central1)

Для работы с s3 из jupyter notebook нужно создать файл **secretkeys.py** со следующим содержимым

```python
KEY_ID = "..."
ACCESS_KEY = "..."
```

файл добавлен в **.gitignore**.

В [01_read_data.ipynb](./01_read_data.ipynb) в разделе **Проверка: объект не найден** есть команда для скачивания файла, в репозитории данные не хранятся. 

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

Команда для запуска обучения в Docker:

```sh
docker compose up
```

При необходимости используйте sudo:

```sh
sudo docker compose up
```

## Jupyter notebooks

- **00_read_data.ipynb**: чтение данных из источника. Создание локальной копии.
- **01_training.ipynb**: обучение модели регрессии.
- **02_pipeline.ipynb**: пайплайн, сохранение модели локально. 
