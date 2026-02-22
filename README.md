# 📈 Overnight News → Open-to-Close Stock Return Prediction (NLP + ML)

This project builds a **leakage-safe machine learning pipeline** that predicts next-day open-to-close stock returns using **overnight financial news headlines** and natural language processing (NLP).

The system transforms unstructured text into numerical features using **TF-IDF**, combines them with simple news statistics, and trains both **regression** and **classification** models to forecast:

- The magnitude of returns  
- The direction of price movement (up/down)

---

## 🚀 Problem Statement

Can overnight news published between **4:00 PM (previous day)** and **9:30 AM (market open)** be used to predict how a stock will move during the trading day?

---

## 🧠 Approach

### 1. Data Processing
- Load multiple years of news TSV files and daily stock price data  
- Standardize column names  
- Convert timestamps to **America/New_York** timezone  
- Filter only overnight headlines  

### 2. Feature Engineering
- Aggregate headlines per ticker per day  
- Create:
  - Combined text field  
  - Number of headlines  
  - Average headline length  

### 3. Text Representation
- TF-IDF Vectorization (unigrams + bigrams, max 20k features)

### 4. Models
- **Ridge Regression** → Predict numeric open-to-close return  
- **Logistic Regression** → Predict direction (up/down)

### 5. Time-Series Safe Training
- Train: 2021–2023  
- Test: 2024  
- Cross-validation using `TimeSeriesSplit`

### 6. Trading Strategy Simulation
- Long if predicted return > 0  
- Short otherwise  

---

## 📊 Results

From the test year (2024):

- Ridge Regression  
  - MAE: **0.122873**  
  - Information Coefficient (Correlation): **0.3180**

- Logistic Regression  
  - Accuracy: **0.6196**  
  - AUC: **0.5845**

- Strategy Statistics  
  - Avg market return: **-0.0372**  
  - Avg strategy return: **0.0389**  
  - Hit-rate (directional accuracy): **59.4%**

---

## 📁 Outputs

- `outputs/test_predictions.csv`  
- `outputs/summary.txt`

---

## ⚙️ How to Run

```bash
pip install numpy pandas scikit-learn scipy
python text.py
