import os, glob
import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)

BASE_DIR = r"C:\Users\loges\Desktop\syndicate-data"
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

print("BASE_DIR:", BASE_DIR)
print("TSV files:", glob.glob(os.path.join(BASE_DIR, "*.tsv")))

news_paths = sorted(glob.glob(os.path.join(BASE_DIR, "*offering*.tsv")))                    # Loading the Data
price_paths = sorted(glob.glob(os.path.join(BASE_DIR, "*price*.tsv")))

if len(news_paths) == 0 or len(price_paths) == 0:
    raise FileNotFoundError(f"Could not find files. news={news_paths}, prices={price_paths}")

news = pd.concat([pd.read_csv(p, sep="\t") for p in news_paths], ignore_index=True)
prices = pd.read_csv(price_paths[0], sep="\t")

news.columns = news.columns.str.strip()
prices.columns = prices.columns.str.strip()

print("Loaded news:", news.shape)
print("Loaded prices:", prices.shape)
print("News columns:", list(news.columns))
print("Price columns:", list(prices.columns))

if "ts" not in news.columns:
    for cand in ["timestamp", "time", "datetime", "date_time", "created_at"]:
        if cand in news.columns:
            news = news.rename(columns={cand: "ts"})
            break

if "ticker" not in news.columns:                                                  # Map ticker
    for cand in ["symbol", "ric", "permno"]:
        if cand in news.columns:
            news = news.rename(columns={cand: "ticker"})
            break

if "headline" not in news.columns:                                             # Map headline
    for cand in ["title", "text", "news_headline"]:
        if cand in news.columns:
            news = news.rename(columns={cand: "headline"})
            break

missing = [c for c in ["ts", "ticker", "headline"] if c not in news.columns]       # Hard stop if missing
if missing:
    raise ValueError(f"Missing required news columns: {missing}. Found: {list(news.columns)}")

if "date" not in prices.columns:                          #Standardize PRICES columns 
    for cand in ["day", "trading_date"]:
        if cand in prices.columns:
            prices = prices.rename(columns={cand: "date"})
            break

if "ticker" not in prices.columns:
    for cand in ["symbol", "ric", "permno"]:
        if cand in prices.columns:
            prices = prices.rename(columns={cand: "ticker"})
            break

if "open" not in prices.columns:
    for cand in ["open_price", "o"]:
        if cand in prices.columns:
            prices = prices.rename(columns={cand: "open"})
            break

if "close" not in prices.columns:
    for cand in ["close_price", "c"]:
        if cand in prices.columns:
            prices = prices.rename(columns={cand: "close"})
            break

missing_px = [c for c in ["date", "ticker", "open", "close"] if c not in prices.columns]
if missing_px:
    raise ValueError(f"Missing required price columns: {missing_px}. Found: {list(prices.columns)}")

print("Final news columns used:", list(news.columns))
print("Final prices columns used:", list(prices.columns))

from datetime import datetime, timedelta, time

news["ts"] = pd.to_datetime(news["ts"], errors="coerce")

if news["ts"].dt.tz is None:
    news["ts"] = news["ts"].dt.tz_localize("America/New_York")
else:
    news["ts"] = news["ts"].dt.tz_convert("America/New_York")

news = news.dropna(subset=["ticker", "ts", "headline"]).copy()
news["date"] = news["ts"].dt.date

def overnight_window(d):
    prev = d - timedelta(days=1)
    start = pd.Timestamp(datetime.combine(prev, time(16, 0)), tz="America/New_York")
    end = pd.Timestamp(datetime.combine(d, time(9, 30)), tz="America/New_York")
    return start, end

starts, ends = [], []
for d in news["date"]:
    s, e = overnight_window(d)
    starts.append(s); ends.append(e)

news["overnight_start"] = starts
news["overnight_end"] = ends

news_overnight = news[(news["ts"] > news["overnight_start"]) & (news["ts"] <= news["overnight_end"])].copy()
print("Overnight news rows:", news_overnight.shape)


prices["date"] = pd.to_datetime(prices["date"], errors="coerce").dt.date                          #Build Target
prices["open"] = pd.to_numeric(prices["open"], errors="coerce")
prices["close"] = pd.to_numeric(prices["close"], errors="coerce")
prices = prices.dropna(subset=["ticker", "date", "open", "close"])
prices = prices[prices["open"] != 0].copy()

prices["ret_oc"] = (prices["close"] - prices["open"]) / prices["open"]
prices["up"] = (prices["ret_oc"] > 0).astype(int)

keys = news_overnight[["ticker", "date"]].drop_duplicates()
df = keys.merge(prices[["ticker", "date", "open", "close", "ret_oc", "up"]],
                on=["ticker", "date"], how="inner")

print("Model frame after merge:", df.shape)


agg = (
    news_overnight                                   #Feature Engineering
    .groupby(["ticker", "date"])
    .agg(
        text=("headline", lambda x: " ".join(x.astype(str))),
        n_headlines=("headline", "count"),
        avg_len=("headline", lambda x: float(np.mean(x.astype(str).str.len())) if len(x) else 0.0),
    )
    .reset_index()
)

df = df.merge(agg, on=["ticker", "date"], how="inner")
df["date_dt"] = pd.to_datetime(df["date"])

print("Final model df:", df.shape)
print("Date range:", df["date_dt"].min().date(), "->", df["date_dt"].max().date())


years = sorted(df["date_dt"].dt.year.unique())                            #Train/Test split (time-based)
if len(years) < 2:
    raise ValueError("Need at least 2 years for a time split.")

test_year = years[-1]
train_years = years[:-1]

train = df[df["date_dt"].dt.year.isin(train_years)].copy()
test  = df[df["date_dt"].dt.year.eq(test_year)].copy()

print("\nTime split:")
print(" Train years:", train_years, "rows:", len(train))
print(" Test year:", test_year, "rows:", len(test))

X_train = train[["text", "n_headlines", "avg_len"]]
X_test  = test[["text", "n_headlines", "avg_len"]]

y_train_reg = train["ret_oc"].values
y_test_reg  = test["ret_oc"].values

y_train_cls = train["up"].values
y_test_cls  = test["up"].values


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, accuracy_score, roc_auc_score
from scipy.stats import pearsonr

tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)

preprocess = ColumnTransformer(
    transformers=[
        ("txt", tfidf, "text"),
        ("num", StandardScaler(with_mean=False), ["n_headlines", "avg_len"]),
    ],
    remainder="drop"
)

train_sorted = train.sort_values("date_dt").reset_index(drop=True)
X_train_sorted = train_sorted[["text", "n_headlines", "avg_len"]]
y_train_reg_sorted = train_sorted["ret_oc"].values
y_train_cls_sorted = train_sorted["up"].values

tscv = TimeSeriesSplit(n_splits=4)

alphas = [0.1, 1.0, 5.0, 10.0]
best_alpha, best_cv_mae = None, 1e9

for a in alphas:
    fold_maes = []
    for tr_idx, va_idx in tscv.split(X_train_sorted):
        X_tr, X_va = X_train_sorted.iloc[tr_idx], X_train_sorted.iloc[va_idx]
        y_tr, y_va = y_train_reg_sorted[tr_idx], y_train_reg_sorted[va_idx]

        pipe = Pipeline([("prep", preprocess), ("model", Ridge(alpha=a, random_state=SEED))])
        pipe.fit(X_tr, y_tr)
        pred_va = pipe.predict(X_va)
        fold_maes.append(mean_absolute_error(y_va, pred_va))

    cv_mae = float(np.mean(fold_maes))
    if cv_mae < best_cv_mae:
        best_cv_mae = cv_mae
        best_alpha = a

print("\nBest Ridge alpha:", best_alpha, "CV MAE:", best_cv_mae)

ridge_pipe = Pipeline([("prep", preprocess), ("model", Ridge(alpha=best_alpha, random_state=SEED))])
ridge_pipe.fit(X_train, y_train_reg)
pred_reg = ridge_pipe.predict(X_test)

mae = mean_absolute_error(y_test_reg, pred_reg)
corr = pearsonr(y_test_reg, pred_reg)[0] if len(y_test_reg) > 2 else np.nan
print("Ridge Test MAE:", mae, "IC Corr:", corr)

Cs = [0.5, 1.0, 2.0, 5.0]
best_C, best_cv_auc = None, -1

for C in Cs:
    fold_aucs = []
    for tr_idx, va_idx in tscv.split(X_train_sorted):
        X_tr, X_va = X_train_sorted.iloc[tr_idx], X_train_sorted.iloc[va_idx]
        y_tr, y_va = y_train_cls_sorted[tr_idx], y_train_cls_sorted[va_idx]

        pipe = Pipeline([
            ("prep", preprocess),
            ("model", LogisticRegression(C=C, max_iter=2000, random_state=SEED, solver="liblinear"))
        ])
        pipe.fit(X_tr, y_tr)
        proba_va = pipe.predict_proba(X_va)[:, 1]
        if len(np.unique(y_va)) == 2:
            fold_aucs.append(roc_auc_score(y_va, proba_va))

    if len(fold_aucs) > 0:
        cv_auc = float(np.mean(fold_aucs))
        if cv_auc > best_cv_auc:
            best_cv_auc = cv_auc
            best_C = C

if best_C is None:
    best_C = 2.0

print("Best LogReg C:", best_C, "CV AUC:", best_cv_auc)

logreg_pipe = Pipeline([
    ("prep", preprocess),
    ("model", LogisticRegression(C=best_C, max_iter=2000, random_state=SEED, solver="liblinear"))
])
logreg_pipe.fit(X_train, y_train_cls)

proba = logreg_pipe.predict_proba(X_test)[:, 1]
pred_cls = (proba >= 0.5).astype(int)

acc = accuracy_score(y_test_cls, pred_cls)
auc = roc_auc_score(y_test_cls, proba) if len(np.unique(y_test_cls)) == 2 else np.nan
print("LogReg Test ACC:", acc, "AUC:", auc)

test_out = test.copy()
test_out["pred_ret"] = pred_reg
test_out["pred_up_proba"] = proba

test_out["pos"] = np.where(test_out["pred_ret"] > 0, 1, -1)
test_out["strat_ret"] = test_out["pos"] * test_out["ret_oc"]

stats = {
    "n": int(len(test_out)),
    "avg_ret": float(test_out["ret_oc"].mean()),
    "avg_strat_ret": float(test_out["strat_ret"].mean()),
    "std_strat_ret": float(test_out["strat_ret"].std(ddof=1)),
    "hit_rate_sign": float((np.sign(test_out["pred_ret"]) == np.sign(test_out["ret_oc"])).mean()),
}

print("\nStrategy stats:", stats)

pred_path = os.path.join(OUT_DIR, "test_predictions.csv")
sum_path = os.path.join(OUT_DIR, "summary.txt")

test_out.to_csv(pred_path, index=False)

with open(sum_path, "w", encoding="utf-8") as f:
    f.write("Overnight News -> Open-to-Close Return (Leakage-safe baseline)\n")
    f.write(f"Seed: {SEED}\n")
    f.write("Overnight window: (prev day 16:00, today 09:30] America/New_York\n")
    f.write(f"Train years: {train_years}\nTest year: {test_year}\n\n")
    f.write(f"Ridge (alpha={best_alpha}) Test MAE: {mae:.6f}, IC Corr: {corr:.4f}\n")
    f.write(f"LogReg (C={best_C}) Test ACC: {acc:.4f}, AUC: {auc:.4f}\n\n")
    f.write(f"Strategy stats: {stats}\n")

print("\nSaved:", pred_path)
print("Saved:", sum_path)

print("\nSanity - Overnight ts min/max:",
      news_overnight["ts"].min(),
      news_overnight["ts"].max())

print(news_overnight[["ticker", "ts", "headline"]].head(3).to_string(index=False))
