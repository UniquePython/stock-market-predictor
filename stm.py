# ----- Imports -----
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import yfinance as yf
from datetime import datetime, timedelta

# ----- Function to get the previous trading day, skipping saturdays and sundays ----
def previous_trading_day():
    today = datetime.now()
    yesterday = today - timedelta(days=1)

    # If yesterday is Saturday (5) or Sunday (6), go back to Friday
    if yesterday.weekday() == 5:  # Saturday
        yesterday -= timedelta(days=1)
    elif yesterday.weekday() == 6:  # Sunday
        yesterday -= timedelta(days=2)

    return yesterday.strftime("%Y-%m-%d")

# ----- Load the data -----
data = yf.download(tickers="AAPL", start="1980-12-12", end=previous_trading_day(), interval="1d")

# ----- Preprocess the dataframe ----
data = data.xs("AAPL", level="Ticker", axis=1) # pyright: ignore[reportOptionalMemberAccess]
data.columns.name = None

# ----- Add a column for the daily return of the stock -----
data['Daily_Return'] = data['Close'].pct_change()

# ----- Add columns for volatilities -----
data['Volatility_30'] = data['Daily_Return'].rolling(30).std()
data['Volatility_180'] = data['Daily_Return'].rolling(180).std()
data['Volatility_360'] = data['Daily_Return'].rolling(360).std()
for col in ['Volatility_30', 'Volatility_180', 'Volatility_360']:
    data[col] *= np.sqrt(252)

# ----- Add columns for moving averages -----
data['MA_30'] = data['Close'].rolling(30).mean()
data['MA_180'] = data['Close'].rolling(180).mean()
data['MA_360'] = data['Close'].rolling(360).mean()

data['MA30_ratio']  = data['Close'] / data['MA_30']
data['MA180_ratio'] = data['Close'] / data['MA_180']
data['MA360_ratio'] = data['Close'] / data['MA_360']

data.drop(["MA_30", "MA_180", "MA_360"], axis=1, inplace=True)

# ----- Create target column -----
data['Target'] = (data['Daily_Return'].shift(-1) > 0).astype(int)

# ----- Drop unusable rows and Close Column -----
data['Log_Return'] = np.log(data['Close']).diff() # pyright: ignore[reportAttributeAccessIssue]
data.drop(["Close", "Daily_Return"], axis=1, inplace=True)
data = data.dropna()

# ----- Create train, val, test split -----
split1 = int(len(data) * 0.8)
split2 = int(len(data) * 0.15)

train = data.iloc[:split1]
val = data.iloc[split1:split1+split2]
test = data.iloc[split1+split2:]

# ----- Scale and separate the data -----
X_cols = [col for col in data.columns if col != 'Target']

y_train = train['Target']
y_val   = val['Target']
y_test  = test['Target']

scaler = StandardScaler()
scaler.fit(train[X_cols])
X_train = pd.DataFrame(scaler.transform(train[X_cols]), columns=X_cols, index=train.index)
X_val   = pd.DataFrame(scaler.transform(val[X_cols]), columns=X_cols, index=val.index)
X_test  = pd.DataFrame(scaler.transform(test[X_cols]), columns=X_cols, index=test.index)
