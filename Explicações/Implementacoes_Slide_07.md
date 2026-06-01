# Slide 07 - Métricas de Desempenho e Erro

## Conteúdo abordado

- **Avaliação de modelos:** separar a base em treino e teste preservando a ordem temporal. Nunca usar funções que embaralhem a série.
- **Validação Cruzada:** técnica para estimar a capacidade de generalização do modelo usando reamostragen dos dados de treinamento.
  - *Holdout:* divide em dois subconjuntos — proporção usual 2/3 treino e 1/3 teste. Simples, mas em bases pequenas pode gerar alta variabilidade.
  - *k-Fold:* divide em k subconjuntos, roda k iterações alternando qual deles é o de validação. Mais robusto, mas não respeita a ordem temporal nativamente.
  - *Walk Forward:* simula o uso real do modelo — treina com o passado disponível e testa no futuro imediato, avançando no tempo. Variantes: janela expansiva, deslizante (tamanho fixo com sobreposição) e disjunta (sem sobreposição).
- **Métricas dependentes de escala:** MAE e RMSE (mesma unidade da série).
- **Métricas independentes de escala:** MAPE, MASE, R², coeficiente de variação — permitem comparar séries com magnitudes diferentes.
- **ME e MPE:** mostram viés direcional (positivo ou negativo), mas podem se cancelar quando há erros opostos.

## Implementação

A função `calcular_metricas_Erro` reproduz o código das páginas 13-16 e retorna MAE, MSE, RMSE, MAPE e MASE. O MASE usa o modelo naive como denominador — se o naive for perfeito (`naive_mae == 0`), o MASE é infinito.

A função `calcular_ME_MPE` foi feita separada porque ME e MPE dependem do sinal do erro e não entraram no retorno da função principal do slide (páginas 9 e 12).

Os valores foram conferidos com a tabela manual dos slides 9-12:

| Métrica | Calculado | Slide |
|---------|-----------|-------|
| ME      | -0,7600   | -0,76 |
| MAE     |  0,7714   |  0,77 |
| RMSE    |  1,4653   |  1,46 |
| MPE     | -18,1429  | -18,14|
| MAPE    |  18,2381  |  18,24|

A parte prática aplica o Holdout da página 17 com a base **fdeaths** (mortes femininas por doenças pulmonares no Reino Unido): treino 1974-1977, teste 1978-1979. A previsão usa o método naive sazonal — o valor previsto de cada mês é o valor observado no mesmo mês do ano anterior.

## Observação sobre o código

O slide faz `np.array(y_true)` sem especificar tipo. Se a entrada for um array de inteiros e depois tentarmos atribuir `np.nan` ao `naive_forecast[0]`, o NumPy lança `ValueError`. Por isso usei `dtype=float` na conversão.

## Dependências

```
pip install numpy pandas matplotlib
```

## Como rodar

```
python Codigo_Slide_07.py
```

A parte do Holdout (fdeaths) faz download via URL do Rdatasets — precisa de internet.
