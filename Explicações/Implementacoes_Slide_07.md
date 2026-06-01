# Slide 07 - Metricas de Desempenho e Erro

Tópicos: avaliação de modelos (treino/teste sem embaralhar), validação cruzada (Holdout, k-Fold, Walk Forward) e métricas de erro com e sem escala.

## Implementação

A função `calcular_metricas_Erro` segue o código das páginas 13-16 e retorna MAE, MSE, RMSE, MAPE e MASE. O MASE usa o modelo naive (valor do período anterior) como denominador.

Adicionei `calcular_ME_MPE` separado para o ME e MPE (slides 9 e 12), já que eles não entram no retorno da função principal.

Os resultados foram conferidos com a tabela manual dos slides:
- ME = -0,76 | MAE = 0,77 | RMSE = 1,46 | MPE = -18,14 | MAPE = 18,24

A parte prática faz o Holdout da página 17 com fdeaths: treino 1974-1977, teste 1978-1979, previsão pelo método naive sazonal (mesmo mês do ano anterior).

**Obs:** usei `dtype=float` na conversão do array para poder atribuir `np.nan` ao primeiro elemento do naive_forecast sem erro de tipo.

**Dependências:** `pip install numpy pandas matplotlib`

**Executar:** `python Codigo_Slide_07.py` (a parte do fdeaths precisa de internet)
