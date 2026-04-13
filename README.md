# Fraud Detection ML API

An end-to-end fraud detection system built using **FastAPI**, **machine learning**, and **lightweight model monitoring**.
The project simulates a real-world fraud scoring service that predicts transaction fraud risk, routes decisions using threshold-based policy logic, and monitors for data drift after deployment.

---

## 🚀 Problem Statement

Financial fraud detection is a highly imbalanced classification problem where missing fraud cases is costly, but excessive false positives can also damage user experience and operations.

This project was designed to simulate a **production-aware fraud detection pipeline**, not just a notebook model.

The system includes:

* multiple ML model baselines
* threshold-based fraud decisioning
* FastAPI deployment
* monitoring + drift detection
* modular project structure for scalability

---

## 🧠 Key Features

* **Multiple model comparison**

  * Logistic Regression
  * Decision Tree
  * Random Forest
  * XGBoost

* **Final selected model**

  * XGBoost chosen based on **PR-AUC**, fraud precision, and balanced recall

* **Fraud decision policy**

  * `approve`
  * `review`
  * `block`

* **Monitoring layer**

  * prediction logging
  * monitoring summary
  * drift detection

* **FastAPI deployment**

  * `/predict`
  * `/health`
  * `/monitoring/summary`
  * `/monitoring/drift`

---

## 📊 Model Comparison

| Model               | Precision (Fraud) | Recall (Fraud) | ROC-AUC | PR-AUC | Verdict                                                        |
| ------------------- | ----------------- | -------------- | ------- | ------ | -------------------------------------------------------------- |
| Logistic Regression | 0.06              | 0.92           | 0.9721  | 0.7189 | Strong baseline, high recall but too many false positives      |
| Decision Tree       | 0.06              | 0.85           | 0.8927  | 0.4508 | Weak standalone tree, mainly useful as baseline comparison     |
| Random Forest       | 0.64              | 0.86           | 0.9807  | 0.8000 | Strong ensemble model with much better precision               |
| XGBoost             | 0.77              | 0.85           | 0.9800  | 0.8659 | Final selected model with best overall fraud detection balance |

---

## 🎯 Final Model Selection

**XGBoost** was selected as the final model because it achieved the best overall balance between:

* fraud precision
* fraud recall
* PR-AUC under severe class imbalance

This made it the strongest candidate for real-world fraud decisioning.

---

## ⚙️ Fraud Decision Logic

The final API uses **threshold-based decisioning** instead of a naive binary cutoff:

* **Approve** → fraud probability < `0.20`
* **Review** → `0.20 ≤ probability < 0.70`
* **Block** → fraud probability ≥ `0.70`

This reflects a more realistic fraud operations workflow.

---

## 📡 Monitoring & Drift Detection

The deployed system also includes a lightweight monitoring layer to simulate production concerns:

* recent fraud probability tracking
* decision-rate monitoring
* transaction amount drift detection
* prediction drift detection

This helps identify whether incoming traffic begins deviating from training/reference behavior.

---

## 🧱 Tech Stack

* **Python**
* **FastAPI**
* **Pandas**
* **Scikit-learn**
* **XGBoost**
* **Joblib**
* **Pydantic**

---

## 📁 Project Structure

```bash
fraud_detection_api/
│
├── app/
│   ├── api/
│   ├── core/
│   ├── models/
│   ├── monitoring/
│   ├── schemas/
│   └── services/
│
├── artifacts/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── scripts/
├── tests/
├── requirements.txt
└── README.md
```

---

## ▶️ Run Locally

### 1. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run training

```bash
python scripts/train_model.py
```

### 4. Start API

```bash
uvicorn app.main:app --reload
```

### 5. Open Swagger docs

```bash
http://127.0.0.1:8000/docs
```

---

## 📌 Future Improvements

* SHAP-based model explainability
* persistent monitoring storage (SQLite/Postgres)
* batch fraud scoring
* alerting pipeline
* dashboard visualization

---

## 👨‍💻 Why This Project Stands Out

This is not just a classification notebook.

It is structured like a **mini production ML system**, covering:

* training
* evaluation
* deployment
* threshold policy
* monitoring
* drift awareness

That makes it much more representative of real ML engineering work.
