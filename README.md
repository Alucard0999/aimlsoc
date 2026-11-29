# Phishing URL Detection with Machine Learning

**English** | [Русский](#русская-версия)

University project for the course "AI: ML for SOC and Threat Intelligence" (IITU, Almaty). Classifies URLs (Logistic Regression, Decision Tree, Random Forest) from lexical URL features, with a Streamlit web interface.

## Key result

On the training dataset PhiUSIIL, F1 = 0.996, but this is a dataset artefact: a three-condition rule ("legitimate = HTTPS, host starts with www., no path, no query") reaches F1 = 0.995. On the independent URL-Phish dataset, F1 drops to 0.29. Host-name-only features reach F1 = 0.658 ± 0.006 on URL-Phish with FPR 0.077 (7 runs). This is better than the baseline, but the detector is not suitable for real-world use.

## Data (not included in the repository)

- PhiUSIIL, UCI, CC BY 4.0: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- URL-Phish v2, Mendeley Data, CC BY 4.0: doi:10.17632/65z9twcx3r.2

Place the downloaded files in `data/raw/`.

## Usage

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/prepare_data.py
python src/prepare_external.py
python src/build_features.py
python src/run_experiment.py 7
python src/summarize.py
python src/train_final.py
streamlit run app.py
```

One seed of the experiment takes about 6 minutes (i5-12450H, no GPU).

## Structure

- `src/` — data preparation, features, experiment, summary tables, final model training
- `results/` — run results and summary tables
- `models/host_rf.joblib` — final Random Forest on host-name features
- `app.py` — Streamlit prototype (single URL and batch CSV)

## Environment

Python 3.14.7, scikit-learn 1.9.1, pandas 3.1.1, NumPy 2.5.5, tldextract 5.4.0, Streamlit 1.67.0.

---

## Русская версия

Учебный проект по курсу «AI: ML for SOC and Threat Intelligence» (IITU, Алматы). Классификация URL (логистическая регрессия, Decision Tree, Random Forest) по лексическим признакам и веб-интерфейс на Streamlit.

### Главный результат

На обучающем датасете PhiUSIIL F1 = 0.996, но это артефакт данных: правило из трёх условий («легитимный = HTTPS, host начинается с www., нет path и query») даёт F1 = 0.995. На независимом датасете URL-Phish F1 падает до 0.29. Признаки только по имени хоста дают на URL-Phish F1 = 0.658 ± 0.006 при FPR 0.077 (7 запусков). Это лучше базы, но детектор для реального использования не годится.

### Данные (в репозиторий не входят)

- PhiUSIIL, UCI, CC BY 4.0: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- URL-Phish v2, Mendeley Data, CC BY 4.0: doi:10.17632/65z9twcx3r.2

Скачанные файлы положить в `data/raw/`.

### Запуск

Команды те же, что в разделе Usage выше. Один запуск эксперимента на семя занимает около 6 минут (i5-12450H, без GPU).

### Структура

- `src/` — подготовка данных, признаки, эксперимент, сводные таблицы, обучение финальной модели
- `results/` — результаты запусков и итоговые таблицы
- `models/host_rf.joblib` — финальный Random Forest по признакам хоста
- `app.py` — Streamlit-прототип (один URL и пакетная проверка CSV)

### Окружение

Python 3.14.7, scikit-learn 1.9.1, pandas 3.1.1, NumPy 2.5.5, tldextract 5.4.0, Streamlit 1.67.0.