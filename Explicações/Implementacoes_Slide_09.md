Slide 09 - Previsoes com Redes Neurais em Series Temporais

O que este slide cobre

1. Redes Neurais e Series Temporais
As Redes Neurais Artificiais (RNA) sao modelos de aprendizado de maquina que aprendem
padroes complexos. Sao mais eficientes que ARIMA e regressao quando os algoritmos
tradicionais falham em capturar relacoes nao lineares ou quando ha muitos dados e
padroes ocultos (sazonalidade irregular). Nao sao indicadas com poucos dados e pouca
variabilidade, situacoes em que ARIMA/regressores (ou SARIMA/SARIMAX) sao mais adequados.

2. Estrutura da RNA
Cada neuronio tem vetor de entradas, pesos sinapticos ajustaveis, bias, funcao de
ativacao e saida: y_k = g(soma(w_km * x_m) + b_k). A rede possui camadas de entrada,
ocultas e de saida.

3. RNAs e Aplicacoes (tabela do slide)
- MLP: series simples (1 a 5 variaveis); entrada de dados passados; ignora a ordem
  temporal, usando apenas valores como features.
- RNN: series com dependencia temporal longa; memoria interna; treino mais lento.
- LSTM/GRU: padroes complexos; captura relacoes de longo prazo sem esquecer o passado.
- CNN: padroes locais; extrai features automaticas; alta complexidade no ajuste.

4. MLP e LSTM
- MLP-Regressor: simples e rapido de treinar, lida bem com padroes estaticos, funciona
  bem com series estacionarias, mas tem janela fixa (nao "lembra" alem dos lags) e
  ignora a ordem temporal.
- LSTM: memoria de longo prazo, preserva a ordem temporal, lida com nao-estacionariedade,
  mas o treinamento e mais lento e possui muitos hiperparametros. O fator de
  esquecimento (forget gate) reduz, mas nao elimina, o risco de overfitting.

O que este codigo faz

PARTE 1 - Previsao com MLP Regressor (pagina 7)
Carrega a base co2 (statsmodels), cria features com janela de 12 lags (create_features),
divide em 80% treino e 20% teste, normaliza as entradas e saidas com StandardScaler,
treina um MLPRegressor com camadas ocultas (50, 25) e plota Real vs. MLP, exibindo o
erro medio absoluto.

PARTE 2 - Previsao com Rede LSTM (paginas 8 a 10)
Carrega e reamostra a base co2 por mes, normaliza com MinMaxScaler e prepara janelas
com create_dataset (LOOK_BACK=12 passos de entrada e HORIZON=24 passos de saida).
Monta um modelo Sequential com uma camada LSTM(64), uma camada densa (32) e a camada
de saida Dense(HORIZON). Compila com Adam, treina por 100 epocas e faz a previsao dos
proximos 24 meses, plotando o historico junto da previsao.

Observacoes
- A camada LSTM usa input_shape=(LOOK_BACK, 1) exatamente como no material; em versoes
  recentes do TensorFlow isso ainda funciona (apenas gera um aviso recomendando uma
  camada Input separada).
- O treino com 100 epocas pode levar algum tempo; para um teste rapido e possivel
  reduzir a variavel EPOCHS. Os imports Dropout, BatchNormalization e Bidirectional
  ficam disponiveis para experimentos (no slide aparecem comentados na arquitetura).

Dependencias necessarias
pip install numpy pandas matplotlib scikit-learn statsmodels tensorflow

Como usar
1. Instale as dependencias acima.
2. Execute: python Codigo_Slide_09.py
3. Resultado:
- Grafico Real vs. MLP e o erro do MLP
- Menor loss de treino da LSTM
- Grafico do historico de CO2 com a previsao de 24 meses

Resumo das Funcoes
1. create_features(data, n_lags=12)
Monta a matriz de entrada (lags) e o vetor alvo para o MLP.
2. create_dataset(serie, look_back, forecast_horizon)
Monta janelas de entrada/saida para a LSTM (sequencia -> sequencia).
3. Sequential([...])
Define a arquitetura da rede LSTM (camada recorrente + densas).

Explicacao do Codigo
O codigo compara duas redes neurais para previsao. O MLP usa uma janela fixa de
valores passados como features e e simples e rapido, mas ignora a ordem temporal. A
LSTM processa a sequencia preservando a ordem temporal e prevendo varios passos a
frente de uma vez (24 meses), ilustrando a vantagem das redes recorrentes em capturar
dependencias de longo prazo nas series temporais.

-



CÓDIGO: 
import warnings
import os
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Reduz logs do TensorFlow

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("\n" + "="*70)
print("SLIDE 09 - PREVISOES COM REDES NEURAIS EM SERIES TEMPORAIS")
print("="*70 + "\n")


# ======================================================================
# PARTE 1 - PREVISAO COM MLP REGRESSOR (pagina 7)
# Multilayer Perceptron: usa uma janela fixa de lags como features.
# ======================================================================
print("[PARTE 1] PREVISAO COM MLP REGRESSOR\n")

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from statsmodels.datasets import co2

# --- Dados e Features ---
data_mlp = co2.load_pandas().data.dropna()
co2_vals = data_mlp['co2'].values


def create_features(data, n_lags=12):
    # Para cada ponto, usa os n_lags valores anteriores como entrada (features)
    return (np.array([data[i - n_lags:i] for i in range(n_lags, len(data))]),
            data[n_lags:])


X, y = create_features(co2_vals)

# --- Treinar a MLP ---
split = int(0.8 * len(X))  # 80% de treino e 20% de teste
X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]

scaler_X, scaler_y = StandardScaler(), StandardScaler()
mlp = MLPRegressor(hidden_layer_sizes=(50, 25), max_iter=500, random_state=42)
mlp.fit(scaler_X.fit_transform(X_train),
        scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel())

# --- Prever e Plotar ---
y_pred = scaler_y.inverse_transform(
    mlp.predict(scaler_X.transform(X_test)).reshape(-1, 1)
).ravel()

plt.figure(figsize=(12, 5))
plt.plot(y_test, label='Real')
plt.plot(y_pred, label='MLP')
plt.legend()
plt.title('Previsao de CO2 com MLP Regressor')
plt.tight_layout()
plt.show()

print(f"Erro: {np.mean(np.abs(y_test - y_pred)):.2f}\n")


# ======================================================================
# PARTE 2 - PREVISAO COM REDE LSTM (paginas 8 a 10)
# LSTM: preserva a ordem temporal e captura dependencias de longo prazo.
# ======================================================================
print("[PARTE 2] PREVISAO COM REDE LSTM\n")

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization, Bidirectional
from tensorflow.keras.optimizers import Adam

# --- Carregar e preparar dados ---
data = co2.load_pandas().data
data = data.resample('ME').mean().ffill()

# --- Normalizacao ---
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data.values)

# --- Parametros consistentes ---
LOOK_BACK = 12   # Janela historica
HORIZON = 24     # Passos a frente para prever
EPOCHS = 100
BATCH_SIZE = 32


# --- Preparar dados para LSTM ---
def create_dataset(serie, look_back=12, forecast_horizon=12):
    X, y = [], []
    for i in range(len(serie) - look_back - forecast_horizon):
        X.append(serie[i:(i + look_back)])
        y.append(serie[i + look_back:i + look_back + forecast_horizon])
    return np.array(X), np.array(y)


X, y = create_dataset(data_scaled.flatten(), look_back=LOOK_BACK, forecast_horizon=HORIZON)
X = X.reshape(X.shape[0], X.shape[1], 1)  # Reformatar para LSTM

# --- Modelo LSTM ---
model = Sequential([
    # Camada LSTM com return_sequences=True para empilhar LSTMs
    LSTM(64, activation='tanh', input_shape=(LOOK_BACK, 1)),
    # BatchNormalization(),
    # Dropout(0.2),  # Regularizacao

    # Camada densa adicional
    Dense(32, activation='relu'),

    # Camada de saida
    Dense(HORIZON)
])

# --- Compilar o modelo ---
model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])

# --- Treinamento ---
history = model.fit(X, y, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)
print(f"Menor Loss de Treino: {np.min(history.history['loss']):.4f}")

# --- Previsao ---
last_window = data_scaled[-LOOK_BACK:].reshape(1, LOOK_BACK, 1)
forecast = model.predict(last_window, verbose=0)
forecast = scaler.inverse_transform(forecast.reshape(-1, 1))

# --- Plot ---
plt.figure(figsize=(12, 5))
plt.plot(data.index, data.values, label='Dados historicos')
future_dates = pd.date_range(data.index[-1], periods=HORIZON + 1, freq='ME')[1:]
plt.plot(future_dates, forecast, 'r-', label=f'Previsao {HORIZON} meses')
plt.title('Previsao de CO2 com LSTM')
plt.legend()
plt.tight_layout()
plt.show()

print("\nFim da execucao\n")
