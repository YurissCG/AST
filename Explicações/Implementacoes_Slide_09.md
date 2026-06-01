# Slide 09 - Previsões com Redes Neurais em Séries Temporais

## Conteúdo abordado

- **RNA para séries temporais:** mais eficiente que ARIMA/regressão quando os algoritmos tradicionais falham em capturar relações não lineares ou quando existem muitos dados com padrões ocultos (ex.: sazonalidade irregular). Não é indicada quando há poucos dados ou pouca variabilidade.
- **Estrutura da RNA:** vetor de entradas xₘ, pesos sinápticos wₖₘ, polarização bₖ, função de ativação φ(·). A saída de cada neurônio é yₖ = g(Σwₖₘxₘ + bₖ).
- **Tipos de RNA para séries temporais:**

| RNA | Indicada para | Entrada | Limitação |
|-----|--------------|---------|-----------|
| MLP | Séries simples, 1-5 variáveis | Janela fixa de lags | Ignora ordem temporal |
| RNN | Dependência temporal longa | Memória interna sequencial | Treino lento, muitos parâmetros |
| LSTM/GRU | Padrões complexos, energia, preços | Relações de longo prazo | Muitos hiperparâmetros |
| CNN | Padrões locais, vibrações | Features automáticas | Alta complexidade |

- **MLP (Multilayer Perceptron):** janela fixa de lags como features, não "lembra" além dos lags fornecidos — ignora a ordem temporal entre eles. Simples, rápido, bom para padrões de curto prazo.
- **LSTM (Long Short-Term Memory):** variante de RNN com memória de longo prazo. Preserva ordem temporal, lida melhor com não-estacionariedade, mas treinamento mais lento e mais hiperparâmetros para ajustar. O *forget gate* reduz overfitting mas não elimina.

## O que o código faz

**MLP (página 7):**
Carrega a base co2 do statsmodels. A função `create_features` constrói a matriz de entrada usando janelas de 12 lags para cada ponto da série. Divisão 80/20, normalização com `StandardScaler` (necessário para o MLP convergir), treinamento com `MLPRegressor(50, 25)` e 500 iterações. Plota real vs. previsto e exibe o MAE.

**LSTM (páginas 8-10):**
Mesma base co2, reamostrada por mês com `ffill` para preencher lacunas. Normalização com `MinMaxScaler` (escala [0,1] adequada para ativação tanh). Janela de entrada `LOOK_BACK=12` e horizonte de saída `HORIZON=24`.

Arquitetura: `LSTM(64, tanh)` → `Dense(32, relu)` → `Dense(24)`. Os imports de `Dropout`, `BatchNormalization` e `Bidirectional` estão no código comentados — estão disponíveis caso queira testá-los, mas foram mantidos fora da arquitetura principal seguindo o slide. Compilação com Adam (lr=0.001) e loss MSE. Treinamento de 100 épocas sem validação separada (igual ao slide).

## Observação

Com 100 épocas pode demorar dependendo da máquina. Para testar rapidamente, reduza `EPOCHS` para 20-30.

## Dependências

```
pip install numpy pandas matplotlib scikit-learn statsmodels tensorflow
```

## Como rodar

```
python Codigo_Slide_09.py
```
