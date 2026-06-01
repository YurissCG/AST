# Slide 08 - Previsão com Regressão em Séries Temporais

Conceitos: variável dependente/independente, intercepto e inclinação (ŷ = b0 + b1·x), regressão simples e múltipla, ARIMA e ARIMAX.

## O que foi implementado

**Parte 1 — Regressão linear (páginas 10-12):**
Dados sintéticos de DriversKilled simulados. Três modelos OLS com statsmodels: tendência, sazonalidade e tendência+sazonalidade. Validação com KFold (k=5) e previsão de 12 meses futuros plotando os três modelos juntos.

**Parte 2 — ARIMA e ARIMAX (páginas 13-14):**
Base Seatbelts do Rdatasets. ARIMA sazonal (m=12) ajustado no período 1980-1983 e previsão de 12 meses. Depois ARIMAX com a variável `drivers` como regressor externo, comparando os dois no mesmo gráfico.

**Obs:** o slide usa o parâmetro `exogenous` no pmdarima, mas na versão 2.x ele foi renomeado para `X`. Troquei nos dois lugares (fit e predict).

**Dependências:** `pip install numpy pandas matplotlib statsmodels scikit-learn pmdarima`

**Executar:** `python Codigo_Slide_08.py`
