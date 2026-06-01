# Slide 07 - Metricas de Desempenho e Erro

## Conteudo do slide

- Avaliacao de Modelos: separar treino/teste, validar com metricas, nunca embaralhar a serie temporal
- Validacao Cruzada: Holdout (2/3 treino, 1/3 teste), k-Fold, Walk Forward (expansiva, deslizante, disjunta)
- Metricas dependentes de escala: MAE e RMSE
- Metricas independentes de escala: MAPE, MASE, R2, coeficiente de variacao
- ME e MPE mostram vies (positivo ou negativo), mas se cancelam quando ha erros opostos

## O que o codigo faz

Implementa a funcao `calcular_metricas_Erro` do professor (paginas 13-16), retornando MAE, MSE, RMSE, MAPE e MASE. O MASE usa o modelo naive (valor do periodo anterior) como referencia.

A funcao `calcular_ME_MPE` foi adicionada para reproduzir a tabela completa dos slides 9 e 12, ja que ME e MPE nao sao retornados pela funcao principal.

O script valida os resultados com os valores calculados a mao no slide:
ME = -0,76 | MAE = 0,77 | RMSE = 1,46 | MPE = -18,14 | MAPE = 18,24

Por fim, aplica o Holdout na base fdeaths (pagina 17): treino 1974-1977, teste 1978-1979, previsao naive sazonal, e plota o grafico equivalente ao do slide 5.

## Correcao necessaria

O slide usa `np.array(y_true)` sem especificar tipo. Se y_true for array de inteiros (como o exemplo da pagina 16) e depois atribuirmos `np.nan`, da ValueError. Por isso usei `dtype=float` na conversao.

## Dependencias

pip install numpy pandas matplotlib

## Como rodar

python Codigo_Slide_07.py

A parte do Holdout (fdeaths) precisa de internet para baixar os dados do Rdatasets.
