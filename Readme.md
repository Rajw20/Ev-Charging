# ⚡ VoltIQ | EV Charging Intelligence

### Smart Analytics. Smarter Charging. Sustainable Mobility.

VoltIQ is a data science and machine learning project designed to analyze electric vehicle (EV) charging sessions, understand charging patterns, monitor energy consumption, and generate intelligent insights through an interactive dashboard.

The project combines **Python, Machine Learning, Data Analysis, and Streamlit** to transform EV charging data into meaningful visualizations and predictive insights.

---

## 🚀 Project Overview

VoltIQ helps explore EV charging behavior and identify important trends in charging operations.

The platform focuses on:
- Analyzing EV charging session data.
- Monitoring energy consumption and charging costs.
- Identifying peak charging hours.
- Comparing charger performance and utilization.
- Applying machine learning to predict energy consumption and charging costs.
- Presenting insights through an interactive dashboard.

## ✨ Key Features

- **Data Cleaning:** Handles missing values, duplicates, and inconsistent data.
- **Exploratory Data Analysis:** Identifies patterns and trends in charging sessions.
- **Feature Engineering:** Creates meaningful features for machine learning.
- **Energy Prediction:** Predicts EV charging energy consumption.
- **Cost Prediction:** Estimates charging session costs.
- **Interactive Dashboard:** Displays KPIs, charts, filters, and model comparisons.
- **Performance Analysis:** Evaluates machine learning models.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Dashboard | Streamlit |
| Model Storage | Joblib |
| Development | Jupyter Notebook, VS Code / PyCharm |

## 📂 Project Structure

```text
VoltIQ/
│
├── dataset/
│   └── ev_charging_data.json
│
├── notebooks/
│   └── analysis.ipynb
│
├── src/
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── prediction.py
│   └── streamlit_app.py
│
├── models/
│   ├── best_energy_model.pkl
│   └── best_cost_model.pkl
│
├── outputs/
│   ├── cleaned_ev_charging_data.csv
│   ├── feature_engineering/
│   └── model_results/
│
├── requirements.txt
├── RUN_DASHBOARD.txt
└── README.md
```

## ⚙️ Installation & Setup

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd VoltIQ
```

**2. Create a virtual environment**

```bash
python -m venv .venv
```

**3. Activate the environment (Windows)**

```powershell
.venv\Scripts\Activate.ps1
```

**4. Install dependencies**

```bash
python -m pip install -r requirements.txt
```

**5. Run the Streamlit dashboard**

```bash
python -m streamlit run src/streamlit_app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## 📊 Dashboard Highlights

The VoltIQ dashboard provides:

- Total charging sessions
- Total energy consumed
- Average charging cost
- Average charging duration
- Charging activity by hour
- Energy consumption trends
- Charger type comparison
- City-wise charging analysis
- Machine learning model performance
- Interactive prediction interface

## 🤖 Machine Learning

VoltIQ includes machine learning workflows for:

- Energy consumption prediction
- Charging cost prediction
- Model training and comparison
- Prediction using engineered features

Model performance can be evaluated using appropriate regression metrics such as MAE, MSE, RMSE, and R².

## 🔮 Future Enhancements

- Real-time EV charging station monitoring.
- EV charging demand forecasting.
- Smart charging recommendations.
- Charging station optimization.
- Integration with live EV charging APIs.
- Advanced predictive analytics.

## 👨‍💻 Author

**Raj Jaiswal**

Aspiring Data Scientist | Python | Machine Learning | Data Analytics

---

⭐ If you find this project interesting, consider giving the repository a star!

**VoltIQ — Powering the Future of Intelligent EV Charging.**