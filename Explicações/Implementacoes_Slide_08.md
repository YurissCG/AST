Slide 08 - Previsao com Regressao em Series Temporais

O que este slide cobre

1. Conceitos de Regressao Linear
Investiga se existe relacao matematica entre duas variaveis (ex.: Idade e Custo),
como medir a forca dessa relacao e como usa-la para prever. A variavel independente
(explanatoria) fica no eixo X e a dependente (resposta) no eixo Y.

2. Intercepto, Coeficiente e Inclinacao
A reta de regressao e dada por y_hat = b0 + b1*x, onde b0 e o intercepto e b1 e a
inclinacao (coeficiente angular). A inclinacao e b1 = soma((xi-x_medio)(yi-y_medio))
/ soma((xi-x_medio)^2) e o intercepto e b0 = y_medio - b1*x_medio. O modelo deve ser
validado com metricas como R2 ou RMSE. A reta nao e uma conexao de pontos, e sim um
modelo que minimiza a soma dos erros quadrados (y_hat diferente de y).

3. Regressao Simples e Multipla
Simples: uma variavel explicativa (Y ~ X). Multipla: varias (Y ~ X1 + X2 + ... + Xn).
Em series temporais, tendencia (trend) e sazonalidade (season) podem ser usadas como
variaveis independentes.

4. Regressao Linear vs. ARIMA vs. ARIMAX
- Regressao linear: tem variaveis explicativas claras, ignora a dependencia temporal
  e busca relacoes de causa-efeito. Se os residuos forem autocorrelacionados, o
  modelo e inadequado.
- ARIMA: series puras com dependencia temporal forte, foco na previsao e nao na
  explicacao. ARIMA padrao e nao sazonal; para series sazonais usa-se SARIMA.
- ARIMAX = ARIMA + variaveis explicativas (independentes).

O que este codigo faz

PARTE 1 - Previsao com Regressao Linear (paginas 10 a 12)
Cria dados sinteticos (DriversKilled simulado), gera as variaveis trend e season e
ajusta tres modelos de regressao com statsmodels:
- Modelo 1: tendencia (DriversKilled ~ trend)
- Modelo 2: sazonalidade (DriversKilled ~ C(season))
- Modelo 3: tendencia + sazonalidade (DriversKilled ~ trend + C(season))
Calcula a validacao cruzada (CV) de cada modelo com KFold (versao simplificada do
material) usando o erro quadratico medio, faz a previsao de 12 meses futuros e plota
a comparacao dos tres modelos.

PARTE 2 - Previsao com ARIMA e ARIMAX (paginas 13 e 14)
Carrega a base Seatbelts (Rdatasets), visualiza a serie DriversKilled, ajusta um
modelo ARIMA sazonal com auto_arima (m=12) usando o periodo 1980-1983 e faz a
previsao de 12 meses. Em seguida, ajusta um modelo ARIMAX usando a variavel
explicativa 'drivers' e compara as duas previsoes em um unico grafico.

Atencao - exogenous vs X
No slide o ARIMAX usa o parametro 'exogenous'. Nas versoes atuais do pmdarima (2.x)
esse parametro foi substituido por 'X'. Para que o codigo rode em uma instalacao
atual da biblioteca, usamos 'X' tanto no ajuste (auto_arima) quanto na previsao
(predict). A logica e o resultado sao os mesmos do material.

Dependencias necessarias
pip install numpy pandas matplotlib statsmodels scikit-learn pmdarima

Como usar
1. Instale as dependencias acima.
2. Execute: python Codigo_Slide_08.py
3. A PARTE 2 baixa a base Seatbelts do repositorio Rdatasets (precisa de internet).
4. Resultado:
- Valores de CV dos tres modelos de regressao
- Grafico comparativo da regressao (tendencia, sazonalidade e combinado)
- Resumo (summary) dos modelos ARIMA e ARIMAX
- Grafico comparativo ARIMA Simples vs. ARIMAX com Drivers

Resumo das Funcoes
1. cv(model, data, target, k)
Calcula o erro quadratico medio por validacao cruzada (KFold) para uma formula de
regressao informada.
2. smf.ols(formula, data).fit()
Ajusta o modelo de regressao linear (statsmodels).
3. auto_arima(...)
Seleciona automaticamente a ordem do modelo ARIMA/ARIMAX (pmdarima).

Explicacao do Codigo
O codigo demonstra duas abordagens de previsao. Primeiro, a regressao linear usa
componentes de tendencia e sazonalidade como variaveis independentes e e validada
por cross-validation. Depois, ARIMA e ARIMAX sao aplicados a base Seatbelts: o ARIMA
usa apenas o historico da serie, enquanto o ARIMAX acrescenta a variavel explicativa
'drivers', ilustrando a diferenca entre previsao pura e previsao com regressores.

-



CÓDIGO: 
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf  # Regressao linear do statsmodels ou sklearn
from sklearn.metrics import mean_squared_error

print("\n" + "="*70)
print("SLIDE 08 - PREVISAO COM REGRESSAO EM SERIES TEMPORAIS")
print("="*70 + "\n")


# ======================================================================
# PARTE 1 - PREVISAO COM REGRESSAO LINEAR (paginas 10 a 12)
# ======================================================================
print("[PARTE 1] PREVISAO COM REGRESSAO LINEAR\n")

# --- Criar dados sinteticos (dados simulados) ---
dates = pd.date_range(start='1980-01-01', periods=192, freq='ME')
np.random.seed(42)
drivers_killed = (np.random.poisson(lam=100, size=len(dates))
                  + np.sin(np.linspace(0, 20, len(dates))) * 20)
data = pd.DataFrame({'date': dates, 'DriversKilled': drivers_killed})
data.set_index('date', inplace=True)

# Criar tendencia e sazonalidade nas variaveis (variaveis independentes)
data['trend'] = np.arange(len(data))
data['season'] = data.index.month

# --- Modelos ---
x1 = smf.ols('DriversKilled ~ trend', data=data).fit()              # Modelo 1: Tendencia
x2 = smf.ols('DriversKilled ~ C(season)', data=data).fit()          # Modelo 2: Sazonalidade
x3 = smf.ols('DriversKilled ~ trend + C(season)', data=data).fit()  # Modelo 3: Tendencia + Sazonalidade


# --- Funcao para calcular Cross-Validation (simplificada) ---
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


# Calcula o CV (erro quadratico medio) para cada modelo
print("CV Tendencia:", cv('DriversKilled ~ trend', data))
print("CV Sazonalidade:", cv('DriversKilled ~ C(season)', data))
print("CV Tendencia+Sazonalidade:", cv('DriversKilled ~ trend + C(season)', data))
print()

# --- Regressao linear realiza previsoes para novos dados ---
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

# --- Plotar os resultados ---
plt.figure(figsize=(12, 6))
plt.plot(data.index, data['DriversKilled'], label='Dados Reais', color='black')
plt.plot(future_data.index, r1, label='Tendencia', color='blue')
plt.plot(future_data.index, r2, label='Sazonalidade', color='red')
plt.plot(future_data.index, r3, label='Tendencia + Sazonalidade', color='green')
plt.legend()
plt.title('Comparacao de Modelos de Previsao (Regressao Linear)')
plt.tight_layout()
plt.show()


# ======================================================================
# PARTE 2 - PREVISAO COM ARIMA E ARIMAX (paginas 13 e 14)
# ======================================================================
print("[PARTE 2] PREVISAO COM ARIMA E ARIMAX\n")

from pmdarima import auto_arima
from statsmodels.datasets import get_rdataset

# --- Carregar dados Seatbelts ---
seatbelts = get_rdataset('Seatbelts', 'datasets').data
seatbelts.index = pd.date_range(start='1969-01', periods=len(seatbelts), freq='ME')

# Visualizacao inicial
plt.figure(figsize=(12, 6))
plt.plot(seatbelts['DriversKilled'])
plt.title('DriversKilled ao longo do tempo')
plt.tight_layout()
plt.show()

# --- Modelo ARIMA padrao (auto.arima) ---
cintos = seatbelts['DriversKilled']['1980-01':'1983-12']
modelo1 = auto_arima(cintos, seasonal=True, m=12, suppress_warnings=True)
print(modelo1.summary())

# Previsao 12 meses
prev1 = modelo1.predict(n_periods=12)
plt.figure(figsize=(12, 6))
plt.plot(cintos.index, cintos, label='Dados historicos')
plt.plot(pd.date_range(start='1984-01', periods=12, freq='ME'), prev1, label='Previsao ARIMA')
plt.legend()
plt.tight_layout()
plt.show()

# --- Modelo ARIMAX com variavel explicativa (drivers) ---
# OBS: nas versoes atuais do pmdarima (2.x) o parametro 'exogenous' foi
# substituido por 'X'. O slide usa 'exogenous'; aqui usamos 'X' para que
# o codigo rode em uma instalacao atual da biblioteca.
motoristas = seatbelts['drivers']['1980-01':'1983-12'].values
modelo2 = auto_arima(cintos, X=motoristas.reshape(-1, 1),
                     seasonal=True, m=12, suppress_warnings=True)
print(modelo2.summary())

# Previsao ARIMAX
motoristas2 = seatbelts['drivers']['1984-01':'1984-12'].values.reshape(-1, 1)
prev2 = modelo2.predict(n_periods=12, X=motoristas2)

# --- Plot comparativo ---
plt.figure(figsize=(12, 6))
plt.plot(cintos.index, cintos, label='Dados historicos')
plt.plot(pd.date_range(start='1984-01', periods=12, freq='ME'), prev1, label='ARIMA Simples')
plt.plot(pd.date_range(start='1984-01', periods=12, freq='ME'), prev2,
         label='ARIMAX com Drivers', color='red')
plt.legend()
plt.title('Comparacao de Modelos ARIMA')
plt.tight_layout()
plt.show()

print("\nFim da execucao\n")
