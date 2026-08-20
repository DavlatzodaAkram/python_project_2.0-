import os
import joblib
import pandas as pd
import gradio as gr

# 1. Загрузка обученной модели 

# пробуем найти файл model.joblib в разных местах
model = None
possible_paths = ["model.joblib", os.path.join("..", "model.joblib")]

for path in possible_paths:
    if os.path.exists(path):
        model = joblib.load(path)
        print(f"Модель загружена из файла: {path}")
        break

if model is None:
    print("ВНИМАНИЕ: файл model.joblib не найден!")
    print("Сначала запустите: python src/train.py")


# 2. Функция предсказания 

def predict_deposit(age, job, marital, education, default, balance,
                    housing, loan, contact, day, month, duration,
                    campaign, pdays, previous, poutcome):
    """Принимает данные клиента и возвращает прогноз."""

    # проверяем что модель загружена
    if model is None:
        return "Ошибка", "0%", "Модель не загружена. Запустите python src/train.py"

    # собираем данные в словарь, потом в DataFrame
    data = {
        "age": int(age),
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": float(balance),
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "day": int(day),
        "month": month,
        "duration": int(duration),
        "campaign": int(campaign),
        "pdays": int(pdays),
        "previous": int(previous),
        "poutcome": poutcome
    }

    input_df = pd.DataFrame([data])

    # получаем предсказание
    try:
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0][1])
    except Exception as e:
        return "Ошибка", "0%", f"Ошибка при предсказании: {str(e)}"

    # формируем ответ
    if prediction == 1:
        result = "YES (Откроет депозит)"
        recommendation = "Клиент скорее всего согласится открыть депозит!"
    else:
        result = "NO (Откажется)"
        recommendation = "Клиент скорее всего откажется от депозита."

    prob_text = f"{probability * 100:.1f}%"

    return result, prob_text, recommendation


# 3. Варианты для выпадающих списков 

job_options = [
    "admin.", "blue-collar", "entrepreneur", "housemaid",
    "management", "retired", "self-employed", "services",
    "student", "technician", "unemployed", "unknown"
]

marital_options = ["married", "single", "divorced"]

education_options = ["primary", "secondary", "tertiary", "unknown"]

yes_no_options = ["yes", "no"]

contact_options = ["cellular", "telephone", "unknown"]

month_options = [
    "jan", "feb", "mar", "apr", "may", "jun",
    "jul", "aug", "sep", "oct", "nov", "dec"
]

poutcome_options = ["unknown", "failure", "other", "success"]


# 4. Создание интерфейса Gradio 

interface = gr.Interface(
    fn=predict_deposit,
    inputs=[
        gr.Number(label="Возраст клиента", value=35, precision=0),
        gr.Dropdown(job_options, label="Профессия (job)", value="management"),
        gr.Dropdown(marital_options, label="Семейное положение (marital)", value="married"),
        gr.Dropdown(education_options, label="Образование (education)", value="tertiary"),
        gr.Dropdown(yes_no_options, label="Просроченный кредит (default)", value="no"),
        gr.Number(label="Баланс на счету в евро (balance)", value=1500.0),
        gr.Dropdown(yes_no_options, label="Есть ипотека (housing)", value="yes"),
        gr.Dropdown(yes_no_options, label="Есть кредит (loan)", value="no"),
        gr.Dropdown(contact_options, label="Тип связи (contact)", value="cellular"),
        gr.Slider(1, 31, step=1, label="День месяца (day)", value=15),
        gr.Dropdown(month_options, label="Месяц звонка (month)", value="may"),
        gr.Number(label="Длительность звонка в секундах (duration)", value=250, precision=0),
        gr.Slider(1, 50, step=1, label="Контактов в этой кампании (campaign)", value=2),
        gr.Number(label="Дней с прошлого контакта, -1 если не было (pdays)", value=-1, precision=0),
        gr.Number(label="Контактов до этой кампании (previous)", value=0, precision=0),
        gr.Dropdown(poutcome_options, label="Результат прошлой кампании (poutcome)", value="unknown"),
    ],
    outputs=[
        gr.Textbox(label="Прогноз (yes / no)"),
        gr.Textbox(label="Вероятность открытия депозита"),
        gr.Textbox(label="Рекомендация"),
    ],
    title="Прогноз банковского депозита",
    description="Введите данные клиента и модель предскажет вероятность открытия депозита.",
)


# 5. Запуск 
if __name__ == "__main__":
    interface.launch()
