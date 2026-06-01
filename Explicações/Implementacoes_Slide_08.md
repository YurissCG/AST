# Slide 08 - Previsão com Regressão em Séries Temporais

## Conteúdo abordado

- **Conceitos de regressão linear:** variável dependente (eixo Y, o que se quer prever) e independente (eixo X, o regressor). A reta é dada por ŷ = b₀ + b₁x, onde b₀ é o intercepto e b₁ a inclinação.
- **Regressão simples vs. múltipla:** simples usa uma variável explanatória (Y ~ X), múltipla usa duas ou mais (Y ~ X₁ + X₂ + ... + Xn).
- **Aplicação em séries temporais:** tendência (`trend`) e sazonalidade (`season`) podem ser usadas como variáveis independentes. Exemplos do slide: `DriversKilled ~ trend`, `DriversKilled ~ trend + season`.
- **Comparação Regressão vs. ARIMA vs. ARIMAX:**
  - Regressão: variáveis explicativas claras, busca relações de causa-efeito, ignora dependência temporal. Se os resíduos forem autocorrelacionados, o modelo é inadequado.
  - ARIMA: foco em previsão pura, usa o histórico da própria série. Padrão não é sazonal — para sazonalidade periódica usa-se SARIMA.
  - ARIMAX: ARIMA com variáveis explicativas externas (exógenas).

## O que o código faz

**Parte 1 — Regressão linear (páginas 10-12):**
Cria dados sintéticos de DriversKilled com tendência senoidal simulada. Ajusta três modelos OLS com statsmodels (tendência, sazonalidade e tendência+sazonalidade), calcula o Cross-Validation com KFold (k=5) para comparar os erros e plota a previsão dos 12 meses seguintes com os três modelos sobrepostos.

**Parte 2 — ARIMA e ARIMAX (páginas 13-14):**
Carrega a base **Seatbelts** do Rdatasets. Ajusta ARIMA sazonal (`auto_arima`, m=12) no período 1980-1983 e faz previsão de 12 meses. Em seguida ajusta ARIMAX usando a variável `drivers` como regressor externo e compara os dois modelos no mesmo gráfico.

## Observação sobre o código

O slide usa o parâmetro `exogenous` no `auto_arima` e no `predict`. Na versão 2.x do pmdarima esse parâmetro foi renomeado para `X`. Troquei nos dois lugares para o código rodar numa instalação atual da biblioteca.

## Dependências

```
pip install numpy pandas matplotlib statsmodels scikit-learn pmdarima
```

## Como rodar

```
python Codigo_Slide_08.py
```

O carregamento da base Seatbelts (Rdatasets) precisa de internet.
