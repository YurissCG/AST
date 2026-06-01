import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from sklearn.metrics import mean_squared_error


dates = pd.date_range(start='1980-01-01', periods=192, freq='ME')
np.random.seed(42)
drivers_killed = (np.random.poisson(lam=100, size=len(dates))
                  + np.sin(np.linspace(0, 20, len(dates))) * 20)
data = pd.DataFrame({'date': dates, 'DriversKilled': drivers_killed})
data.set_index('date', inplace=True)

data['trend'] = np.arange(len(data))
data['season'] = data.index.month

x1 = smf.ols('DriversKilled ~ trend', data=data).fit()
x2 = smf.ols('DriversKilled ~ C(season)', data=data).fit()
x3 = smf.ols('DriversKilled ~ trend + C(season)', data=data).fit()


def cv(model, data, target='DriversKilled', k=5):
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=k)
    errors = []
    for train_idx, test_idx in kf.split(data):
        train = data.iloc[train_idx]
        test = data.iloc[test_idx]
        m = smf.ols(model, data=train).fit()
        pred = m.predict(test)
        errors.append(mean_squared_error(test[target], pred))
    return np.mean(errors)


print("CV Tendencia:", cv('DriversKilled ~ trend', data))
print("CV Sazonalidade:", cv('DriversKilled ~ C(season)', data))
print("CV Tendencia+Sazonalidade:", cv('DriversKilled ~ trend + C(season)', data))
print()

future_dates = pd.date_range(start=data.index[-1] + pd.Timedelta(days=1),
                             periods=12, freq='ME')
future_data = pd.DataFrame({
    'date': future_dates,
    'trend': np.arange(len(data), len(data) + 12),
    'season': [d.month for d in future_dates]
})
future_data.set_index('date', inplace=True)

r1 = x1.predict(future_data)
r2 = x2.predict(future_data)
r3 = x3.predict(future_data)

plt.figure(figsize=(12, 6))
plt.plot(data.index, data['DriversKilled'], label='Dados Reais', color='black')
plt.plot(future_data.index, r1, label='Tendencia', color='blue')
plt.plot(future_data.index, r2, label='Sazonalidade', color='red')
plt.plot(future_data.index, r3, label='Tendencia + Sazonalidade', color='green')
plt.legend()
plt.title('Comparacao de Modelos de Previsao (Regressao Linear)')
plt.tight_layout()
plt.show()


from pmdarima import auto_arima
from statsmodels.datasets import get_rdataset

seatbelts = get_rdataset('Seatbelts', 'datasets').data
seatbelts.index = pd.date_range(start='1969-01', periods=len(seatbelts), freq='ME')

plt.figure(figsize=(12, 6))
plt.plot(seatbelts['DriversKilled'])
plt.title('DriversKilled ao longo do tempo')
plt.tight_layout()
plt.show()

cintos = seatbelts['DriversKilled']['1980-01':'1983-12']
modelo1 = auto_arima(cintos, seasonal=True, m=12, suppress_warnings=True)
print(modelo1.summary())

prev1 = modelo1.predict(n_periods=12)
plt.figure(figsize=(12, 6))
plt.plot(cintos.index, cintos, label='Dados historicos')
plt.plot(pd.date_range(start='1984-01', periods=12, freq='ME'), prev1, label='Previsao ARIMA')
plt.legend()
plt.tight_layout()
plt.show()

# pmdarima 2.x renomeou 'exogenous' para 'X'
motoristas = seatbelts['drivers']['1980-01':'1983-12'].values
modelo2 = auto_arima(cintos, X=motoristas.reshape(-1, 1),
                     seasonal=True, m=12, suppress_warnings=True)
print(modelo2.summary())

motoristas2 = seatbelts['drivers']['1984-01':'1984-12'].values.reshape(-1, 1)
prev2 = modelo2.predict(n_periods=12, X=motoristas2)

plt.figure(figsize=(12, 6))
plt.plot(cintos.index, cintos, label='Dados historicos')
plt.plot(pd.date_range(start='1984-01', periods=12, freq='ME'), prev1, label='ARIMA Simples')
plt.plot(pd.date_range(start='1984-01', periods=12, freq='ME'), prev2,
         label='ARIMAX com Drivers', color='red')
plt.legend()
plt.title('Comparacao de Modelos ARIMA')
plt.tight_layout()
plt.show()

