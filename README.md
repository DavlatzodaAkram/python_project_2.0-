# ML Inference API — Прогноз банковского депозита

Финальный проект по машинному обучению: обучаем модель на данных банковской маркетинговой кампании (`data/bank.csv`) и оборачиваем её в **API** (FastAPI) и **Интерфейс** (Gradio).

## Структура

```text
IBT - ML project/
├── data/
│   └── bank.csv             # датасет (Bank Marketing Dataset)
├── notebooks/
│   └── eda.ipynb            # EDA-ноутбук с анализом данных
├── src/
│   └── train.py             # обучение пайплайна -> model.joblib
├── app/
│   ├── main.py              # FastAPI-сервис: /predict, /health
│   └── gradio_app.py        # Gradio веб-интерфейс в браузере
├── predict_example.py       # пример запроса к API из Python
├── model.joblib             # создаётся после python src/train.py
├── requirements.txt
└── README.md
```

## Установка

```bash
pip install -r requirements.txt
```

## 1. Обучить модель

Из корня репозитория:

```bash
python src/train.py
```

Скрипт выполнит:
1. Загрузку `data/bank.csv`
2. Сборку ML-пайплайна (`ColumnTransformer` + `RandomForestClassifier`)
3. Оценку метрик (Accuracy, ROC-AUC, сравнение с Baseline и кросс-валидация)
4. Сохранение единого объекта в `model.joblib`

## 2. Запустить FastAPI API

```bash
uvicorn app.main:app --reload
```

Сервис поднимется на **http://127.0.0.1:8000**.

## 3. Отправить запрос к API

### а) Через браузер (Swagger UI)
Откройте **http://127.0.0.1:8000/docs**
Выберите `POST /predict` → нажмите **Try it out** → нажмите **Execute**.

### б) Через Python-скрипт
В отдельном терминале запустите:
```bash
python predict_example.py
```

### в) Через curl (в терминале)
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35, "job": "management", "marital": "married", "education": "tertiary",
    "default": "no", "balance": 1500, "housing": "yes", "loan": "no",
    "contact": "cellular", "day": 15, "month": "may", "duration": 250,
    "campaign": 2, "pdays": -1, "previous": 0, "poutcome": "unknown"
  }'
```

## 4. (Опционально) Запуск веб-интерфейса Gradio

Если вам нужен удобный графический интерфейс в браузере с кнопочками:

```bash
python app/gradio_app.py
```
Интерфейс откроется по адресу **http://127.0.0.1:7860**.
