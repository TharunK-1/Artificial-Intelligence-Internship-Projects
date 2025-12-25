import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

data = yf.download("AAPL", start="2018-01-01", end="2024-01-01")
data = data[['Close']]
data['Prediction'] = data['Close'].shift(-1)
data.dropna(inplace=True)

X = np.array(data[['Close']])
y = np.array(data['Prediction'])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
mse = mean_squared_error(y_test, predictions)

print("MSE:", mse)
print("Next Day Price Prediction:", model.predict([[data['Close'].iloc[-1]]])[0])
