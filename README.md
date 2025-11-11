# CardioCheck : Heart Disease Risk Predictor API  
**Python • FastAPI • Scikit-learn • Ensemble Model**

CardioCheck is a production-ready, machine-learning powered API that predicts a patient's risk of heart disease based on clinical health metrics.  
The project includes a complete preprocessing pipeline, model training flow, and an easy-to-use REST API built with FastAPI.

---

## 🔥 Features

- **End-to-End ML Pipeline**: Preprocessing, encoding, scaling, training, saving model
- **Ensemble Prediction Engine**: Logistic Regression + Random Forest + KNN (Soft Voting)
- **Risk Classification**: Returns prediction class (0/1), risk label, and probability
- **Swagger UI Integration**: Automatic API documentation at `/docs`
- **JSON-based Input**: Simple request body with health metrics
- **High Accuracy Evaluation**: Metrics include accuracy, precision, recall, and F1 score

---

## 🛠️ Tech Stack

**Backend**: FastAPI  
**Machine Learning**: Scikit-learn, Pandas, NumPy  
**Model Storage**: Joblib  
**Server**: Uvicorn  
**Tools**: Jupyter Notebook for data preprocessing & model training  

---

## ✅ Getting Started

Follow these steps to set up and run the project locally.

---

### ✅ Prerequisites

- Python 3.9 or higher
- pip
- venv (recommended)
- Jupyter or Google Colab (for training)

---

## 📥 Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/CardioCheck-API
cd CardioCheck-API
