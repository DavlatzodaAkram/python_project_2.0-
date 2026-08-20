import requests

URL = "http://127.0.0.1:8000"

# 1) проверка здоровья
health = requests.get(f"{URL}/health")
print("GET /health ->", health.json())

# 2) предсказание
payload = {
    "age": 35,
    "job": "management",
    "marital": "married",
    "education": "tertiary",
    "default": "no",
    "balance": 1500.0,
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "day": 15,
    "month": "may",
    "duration": 250,
    "campaign": 2,
    "pdays": -1,
    "previous": 0,
    "poutcome": "unknown"
}

response = requests.post(f"{URL}/predict", json=payload)
print("POST /predict ->", response.status_code)
print("ответ:", response.json())
