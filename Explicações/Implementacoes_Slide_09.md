# Slide 09 - Previsoes com Redes Neurais em Series Temporais

## Conteudo do slide

- RNA para ST: mais eficiente que ARIMA/regressao quando ha nao-linearidade e muitos dados com padroes ocultos
- RNA nao e indicada com poucos dados ou pouca variabilidade
- MLP: janela fixa de lags como features, ignora ordem temporal, simples e rapido
- LSTM: memoria de longo prazo, preserva ordem temporal, treino mais lento e muitos hiperparametros
- Tabela comparativa: MLP, RNN, LSTM/GRU, CNN - cada um indicado para um tipo de serie

## O que o codigo faz

Parte 1 (MLP, pagina 7): carrega a base co2 do statsmodels, cria features com janela de 12 lags, divide 80/20, normaliza com StandardScaler e treina MLPRegressor com camadas (50, 25). Plota Real vs. MLP e exibe o erro medio absoluto.

Parte 2 (LSTM, paginas 8-10): reamostra co2 por mes, normaliza com MinMaxScaler e prepara janelas com LOOK_BACK=12 e HORIZON=24. Treina Sequential com LSTM(64) + Dense(32) + Dense(24) por 100 epocas e plota a previsao dos proximos 24 meses junto do historico.

## Observacoes

O treinamento com 100 epocas pode demorar. Para testar mais rapido, basta reduzir a variavel EPOCHS no codigo.

Os imports de Dropout, BatchNormalization e Bidirectional estao disponiveis mas comentados, exatamente como aparecem no slide do professor.

## Dependencias

pip install numpy pandas matplotlib scikit-learn statsmodels tensorflow

## Como rodar

python Codigo_Slide_09.py
