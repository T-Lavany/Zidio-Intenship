import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.metrics import mean_squared_error
import yfinance as yf
data = yf.download('AAPL', start='2015-01-01', end='2024-12-31')
data = data[['Close']].reset_index()
print(data.head())
plt.figure(figsize=(12,6))
plt.plot(data['Date'], data['Close'])
plt.title('AAPL Closing Price')
plt.xlabel('Date')
plt.ylabel('Close Price USD')
plt.show()
from statsmodels.tsa.stattools import adfuller
result = adfuller(data['Close'])
print(f'ADF Statistic: {result[0]}')
print(f'p-value: {result[1]}')
data['Close_diff'] = data['Close'].diff().dropna()
model = ARIMA(data['Close'], order=(5,1,0))
model_fit = model.fit()
print(model_fit.summary())
forecast = model_fit.forecast(steps=30)
print('Next 30 days forecast:')
print(forecast)
prophet_data = data.rename(columns={'Date': 'ds', 'Close': 'y'})
model = Prophet()
model.fit(prophet_data)
future = model.make_future_dataframe(periods=30)
forecast = model.predict(future)
model.plot(forecast)
plt.show()
train = data[:int(0.8*len(data))]
test = data[int(0.8*len(data)) :]

model = ARIMA(train['Close'], order=(5,1,0))
model_fit = model.fit()
predictions = model_fit.forecast(steps=len(test))
rmse = np.sqrt(mean_squared_error(test['Close'], predictions))
print(f'RMSE: {rmse}')

plt.figure(figsize=(12,6))
plt.plot(train['Date'], train['Close'], label='Train')
plt.plot(test['Date'], test['Close'], label='Test')
plt.plot(test['Date'], predictions, label='ARIMA Forecast')
plt.legend()
plt.show()
