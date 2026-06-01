# Slide 09 - Previsões com Redes Neurais em Séries Temporais

RNA para séries temporais: quando usar (dados não-lineares, muita variabilidade) e quando não usar (poucos dados, padrões simples). Tipos: MLP, RNN, LSTM/GRU, CNN.

## MLP (página 7)

Base co2 do statsmodels. A função `create_features` constrói janelas de 12 lags como entrada. Divisão 80/20, normalização com StandardScaler e MLPRegressor com camadas (50, 25). O gráfico compara real vs. previsto no conjunto de teste.

## LSTM (páginas 8-10)

Mesma base co2, reamostrada por mês. Normalização com MinMaxScaler. Janela de entrada LOOK_BACK=12 e horizonte de saída HORIZON=24.

Arquitetura: LSTM(64, tanh) → Dense(32, relu) → Dense(24). Os imports de Dropout, BatchNormalization e Bidirectional estão no código mas comentados, igual ao slide. Treinamento com Adam (lr=0.001), loss MSE, 100 épocas.

Se quiser rodar mais rápido, reduza a variável `EPOCHS`.

**Dependências:** `pip install numpy pandas matplotlib scikit-learn statsmodels tensorflow`

**Executar:** `python Codigo_Slide_09.py`
