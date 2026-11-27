"""Published numbers of Omole & Enke (2024), hard-coded for side-by-side comparison.

Source: O. Omole, D. Enke, "Deep learning for Bitcoin price direction prediction: models
and trading strategies empirically compared", Financial Innovation 10:117 (2024),
doi:10.1186/s40854-024-00643-1 - Tables 1, 2, 3, 4, 5 and 6 (transcribed from the open
access full text, research/cache/paper.txt). Daily BTC, 87 on-chain metrics, test = last
729 days (~20%).
"""
from __future__ import annotations

import pandas as pd

CITATION = ("Omole & Enke (2024), *Deep learning for Bitcoin price direction prediction*, "
            "Financial Innovation 10:117, doi:10.1186/s40854-024-00643-1")
CITATION_SHORT = "Omole & Enke 2024"

#: paper dataset label -> our fs key
DATASET_KEYS = {"Boruta": "boruta", "GA": "ga", "LightGBM": "lightgbm", "AllData": "all",
                "Univariate": "univariate"}
MODEL_KEYS = {"CNN–LSTM": "cnn_lstm", "LSTNet": "lstnet", "TCN": "tcn", "ARIMA": "arima"}

# Table 1: number of features per dataset
TABLE1 = {"boruta": 26, "ga": 42, "lightgbm": 43, "all": 87, "univariate": 1}

# Table 2: (seed mean, seed sd, window mean, window sd, overall max)
_T2 = """
Boruta CNN–LSTM 0.7439 0.050 0.7934 0.030 0.8244
GA CNN–LSTM 0.6099 0.050 0.6090 0.099 0.7431
LightGBM CNN–LSTM 0.6959 0.057 0.6623 0.049 0.7662
AllData CNN–LSTM 0.5667 0.058 0.5642 0.053 0.6891
Univariate CNN–LSTM 0.5048 0.006 0.5059 0.007 0.5099
Boruta LSTNet 0.5930 0.033 0.5806 0.062 0.6488
GA LSTNet 0.5372 0.026 0.5334 0.078 0.6667
LightGBM LSTNet 0.5588 0.027 0.5752 0.085 0.7064
AllData LSTNet 0.5647 0.036 0.5705 0.101 0.7449
Univariate LSTNet 0.5088 0.004 0.5090 0.013 0.5298
Boruta TCN 0.6701 0.042 0.7016 0.016 0.7194
GA TCN 0.5958 0.057 0.5734 0.037 0.6699
LightGBM TCN 0.5963 0.045 0.5935 0.056 0.6602
AllData TCN 0.6546 0.049 0.5867 0.059 0.7194
Univariate TCN 0.5114 0.008 0.5093 0.004 0.5282
Boruta ARIMA 0.5280 0.000 0.5381 0.006 0.5416
GA ARIMA 0.5061 0.000 0.5045 0.001 0.5061
LightGBM ARIMA 0.5198 0.000 0.5042 0.011 0.5198
AllData ARIMA 0.5225 0.000 0.5203 0.003 0.5225
Univariate ARIMA 0.5184 0.000 0.5078 0.013 0.5184
"""


def table2() -> pd.DataFrame:
    rows = []
    for line in _T2.strip().splitlines():
        ds, model, sm, ss, wm, ws, mx = line.split()
        rows.append({"model": MODEL_KEYS[model], "fs": DATASET_KEYS[ds], "seed_mean": float(sm),
                     "seed_sd": float(ss), "window_mean": float(wm), "window_sd": float(ws),
                     "max": float(mx)})
    return pd.DataFrame(rows)


# Table 3: Wilcoxon, Boruta + CNN-LSTM vs ... -> (statistic, p-value, conclusion)
_T3 = """
GA CNN–LSTM 2 0.0029
LightGBM CNN–LSTM 13 0.0830
AllData CNN–LSTM 0 0.0010
Univariate CNN–LSTM 0 0.0010
Boruta LSTNet 0 0.0010
GA LSTNet 0 0.0010
LightGBM LSTNet 0 0.0010
AllData LSTNet 0 0.0010
Univariate LSTNet 0 0.0010
Boruta TCN 5 0.0098
GA TCN 0 0.0010
LightGBM TCN 0 0.0010
AllData TCN 1 0.0019
Univariate TCN 0 0.0010
Boruta ARIMA 0 0.0010
GA ARIMA 0 0.0010
LightGBM ARIMA 0 0.0010
AllData ARIMA 0 0.0010
Univariate ARIMA 0 0.0010
"""


def table3() -> pd.DataFrame:
    rows = []
    for line in _T3.strip().splitlines():
        ds, model, stat, p = line.split()
        rows.append({"model": MODEL_KEYS[model], "fs": DATASET_KEYS[ds], "statistic": float(stat),
                     "p_value": float(p), "conclusion": "Reject null" if float(p) < 0.05 else "Accept null"})
    return pd.DataFrame(rows)


# Table 4: Friedman, all models
TABLE4 = {"statistic": 178.0, "p_value": 7.202e-28, "conclusion": "Reject null"}

# Table 5: Boruta + CNN-LSTM test metrics
TABLE5 = {"accuracy": 0.8244, "recall": 0.8078, "precision": 0.8309, "f1": 0.8192, "auc": 0.8242,
          "mcc": 0.6489}

# Table 6: trading simulation of Boruta + CNN-LSTM (start $1000, reinvest, 30% tax, 0.5% cost)
TABLE6 = pd.DataFrame([
    ("buy_and_sell", "long", 437.2461, 0.1312, 0.4787, 3.1488, -0.1131, 203),
    ("buy_and_sell", "short", 1084.1600, 0.1814, 0.5213, 3.1562, -0.0582, 204),
    ("buy_and_sell", "long_short", 6653.7497, 1.8583, 0.5583, 3.1759, -0.0704, 406),
    ("price_protection", "long", -8.6255, -0.0003, 0.9369, 12.3345, -0.5761, 25),
    ("price_protection", "short", 107.7501, 0.0075, 0.7901, 7.2039, -0.5035, 84),
    ("price_protection", "long_short", 35.5278, 0.0022, 0.0658, 9.3113, -0.5761, 48),
    ("macd", "long", -45.0594, -0.0023, 0.5199, 10.2983, -0.7116, 33),
    ("macd", "short", -29.3954, -0.0023, 0.4801, 8.0177, -0.4840, 32),
    ("macd", "long_short", -55.5873, -0.0032, 0.0892, 9.2961, -0.7968, 65),
], columns=["strategy", "position", "annual_return_pct", "sharpe", "exposure", "volatility_pct",
            "mdd", "trades"])

#: Ground-truth (100% accurate) annual returns quoted in the text next to Table 6
ORACLE_ANNUAL = {"long": 918.0, "short": 1803.0, "long_short": 20453.0}
