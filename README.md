# 🌐 Network Intrusion Detection System (NIDS)

A Machine Learning-powered Intrusion Detection System designed to classify network traffic as Benign or Malicious in real time.

The project integrates a trained Random Forest model with a modern FastAPI backend and an interactive TailwindCSS frontend for live testing and visualization.

---

## 🚀 Features

* 🔍 **Real-time Intrusion Classification** using a pre-trained Random Forest model (99.84% accuracy).
* ⚙️ **FastAPI-based backend** that serves predictions through REST endpoints.
* 🧠 **Dynamic Web Interface** built with TailwindCSS for interactive prediction testing.
* 📊 **Auto-generated form** that adapts to model features fetched from the backend (`/get_form_features`).
* 🧾 **Explainability Support** — top 10 network flow features used for live predictions.
* 🔒 **CORS-enabled API** for smooth frontend-backend integration.
* 🧪 **Dedicated Test Endpoint** (`/test_dos_attack`) to verify detection against real-world attack vectors (e.g., DoS Hulk).

---

## 🏗️ Tech Stack

| Component | Technology |
| :--- | :--- |
| **Frontend** | HTML, TailwindCSS, JavaScript |
| **Backend** | FastAPI, Uvicorn |
| **Modeling** | Scikit-learn, Joblib |
| **Data Processing** | Pandas, NumPy |
| **Storage** | JSON artifact files (features, scaler, class names, etc.) |

---
## ⚙️ Setup Instructions

### 1️⃣ Clone the Repository

git clone [https://github.com/AasthaAanchal/Network-Intrusion-Detection-System.git](https://github.com/AasthaAanchal/Network-Intrusion-Detection-System.git)
cd Network-Intrusion-Detection-System


👩‍💻 Author
Aastha Aanchal