# Slide 08 - Previsao com Regressao em Series Temporais

## Conteudo do slide

- Regressao linear: y_hat = b0 + b1*x, onde b0 e intercepto e b1 e inclinacao
- Regressao simples (Y ~ X) e multipla (Y ~ X1 + X2 + ... + Xn)
- Para series temporais, tendencia (trend) e sazonalidade (season) podem ser usadas como variaveis independentes
- ARIMA: foco em previsao pura, usa historico da serie; SARIMA para series sazonais
- ARIMAX = ARIMA + variaveis explicativas (independentes)
- Regressao linear ignora dependencia temporal; se residuos forem autocorrelacionados, o modelo e inadequado

## O que o codigo faz

Parte 1: cria dados sinteticos (DriversKilled simulado), ajusta tres modelos de regressao com statsmodels (tendencia, sazonalidade, tendencia+sazonalidade), calcula o CV com KFold e plota a previsao de 12 meses comparando os tres modelos.

Parte 2: carrega a base Seatbelts do Rdatasets, ajusta ARIMA sazonal com auto_arima (m=12) no periodo 1980-1983 e faz a previsao de 12 meses. Depois ajusta ARIMAX com a variavel 'drivers' como regressor externo e plota a comparacao entre os dois modelos.

## Correcao necessaria

O slide usa o parametro `exogenous` no ARIMAX, mas nas versoes atuais do pmdarima (2.x) esse parametro foi renomeado para `X`. Usei `X` tanto no ajuste quanto na previsao para o codigo rodar na instalacao atual da biblioteca.

## Dependencias

pip install numpy pandas matplotlib statsmodels scikit-learn pmdarima

## Como rodar

python Codigo_Slide_08.py

A parte do ARIMA carrega a base Seatbelts do Rdatasets (precisa de internet).
