# Прогнозування відтоку клієнтів
Власюк Олег Андрійович, Львівська політехніка. Один локальний проєкт для ЛР1–6 з MLOps.

Реалізація підготовлена за шістьма наданими методичками. Референс структури курсу — [проєкт Маргарити Пилипаки](https://github.com/rita888pylypaka/PIR). Це самостійний локальний репозиторій із власною Git-історією. Дані Telco Customer Churn отримано з наданого архіву. [Сторінка набору даних](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Підготовка
Команди виконуються з кореня проєкту на Linux. CI та Docker використовують Python 3.11.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

## ЛР1. Базова модель
```sh
python src/train.py > reports/baseline.log && cat reports/baseline.log
```
Скрипт читає data/raw/churn.csv, виключає customerID і відокремлює Churn. Розбиття стратифіковане, 80/20, seed 42. Перетворення ознак навчаються лише на навчальній частині. Зберігаються models/baseline_model.joblib і reports/baseline_metrics.json з accuracy, precision, recall, F1, ROC-AUC та SHA-256 CSV. Великі згенеровані моделі залишаються локально.

## ЛР2. Валідація й версія даних
```sh
python src/validate_data.py
python src/version_data.py
```
Вихід — reports/data_validation_report.json та data/processed/churn_v1.csv з метаданими. Критичні помилки завершують валідацію з кодом 1. Пропуски TotalCharges заповнюються нулем, пропуски tenure і MonthlyCharges блокують версіонування. Для зміненого джерела передайте --version v2. Повторний запуск із тим самим джерелом зберігає метадані.

## ЛР3. Два експерименти й реєстр
```sh
export MLFLOW_TRACKING_URI=sqlite:///mlflow_vlasiuk.db
python src/train.py --experiments > reports/experiments.log && cat reports/experiments.log
mlflow ui --backend-store-uri "$MLFLOW_TRACKING_URI" --host 127.0.0.1 --port 5000
```
Два MLflow runs навчають LogisticRegression та RandomForestClassifier на тому самому розбитті версії v1. Для іншої версії додайте --processed data/processed/churn_v2.csv. Перевіряється SHA-256 із метаданих. Модель з найбільшим ROC-AUC реєструється як CustomerChurnClassifier, зберігається у models/latest_model.joblib. Скрипт створює reports/model_selection.md із run ID та версією реєстру і reports/latest_metrics.json. У MLflow UI відкрийте експеримент customer-churn-vlasiuk та Models → CustomerChurnClassifier.

## ЛР4. API й контейнер
Після ЛР3 запустіть локальний сервер або контейнер. Для другого варіанта потрібен Docker daemon.

```sh
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```sh
docker build -t churn-api .
mkdir -p logs
docker run --rm -p 127.0.0.1:8001:8000 -v "$PWD/logs:/srv/churn/logs" churn-api
```

У другому терміналі виконайте перевірки. Порт 8000 відповідає локальному серверу, 8001 — контейнеру. Swagger UI розташований на /docs.

```sh
url=http://127.0.0.1:8001
curl -fsS "$url/health"
curl -fsS "$url/predict" -H 'Content-Type: application/json' --data-binary @examples/predict_request.json
```

## ЛР5. CI/CD
```sh
python -m compileall -q src app tests
python -m pytest -q
```
Workflow .github/workflows/mlops-ci.yml перевіряє push і pull request для main/master. Етапи охоплюють встановлення залежностей, тести, валідацію, версіонування, навчання, MLflow, збірку та HTTP-перевірку контейнера. Звіти навчання й приклад журналу завантажуються як артефакт laboratory-results. Інформація про наступний етап доставки є в reports/cicd_notes.md.

## ЛР6. Логи, drift і політика перенавчання
```sh
for i in 1 2 3; do curl -fsS "$url/predict" -H 'Content-Type: application/json' --data-binary @examples/predict_request.json; done
tail -n 3 logs/predictions.jsonl
python src/detect_drift.py --reference data/processed/churn_v1.csv --current data/monitoring/production_sample.csv
```
Демонстраційна вибірка містить 24 клієнти, відібрані з v1 із seed 42. Їхні місячні платежі збільшено на 40 %. Скрипт читає обидва CSV і записує тільки reports/drift_report.json. Поріг зміни середнього — понад 20 %. За відсутності порівнюваних значень результат ознаки невизначений. Умови перегляду моделі описано у reports/retraining_policy.md.

## Фактичні локальні перевірки
Валідація пройшла для 7 043 рядків і 21 колонки, виявлено 11 пропусків TotalCharges та 0 дублікатів. Хеш версії v1 починається з d4ac02e925c6a95b. Відносна зміна MonthlyCharges на демонстраційній вибірці становить 23,55 %. Результати перевірок входять до reports/. Шість тестів обробки даних пройшли через unittest.

Для нової реалізації залишаються непідтвердженими навчання sklearn, два MLflow runs, реєстрація, HTTP-відповіді, збірка образу й GitHub Actions. Локальне середовище не має встановлених ML-залежностей та доступу до Docker daemon. Попередні вимірювання з іншої реалізації винесено за межі репозиторію.
