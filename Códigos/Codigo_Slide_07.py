import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("\n" + "="*70)
print("SLIDE 07 - METRICAS DE DESEMPENHO E ERRO")
print("="*70 + "\n")


# ----------------------------------------------------------------------
# Calcula as metricas de erro entre os valores reais e os previstos.
#
# Observacao importante (correcao de robustez):
# O slide faz "y_true = np.array(y_true)" e depois "naive_forecast[0] = np.nan".
# Se a entrada for um array de inteiros (como o exemplo da pagina 16),
# atribuir np.nan a um array int gera ValueError. Por isso convertemos
# explicitamente para float (dtype=float), mantendo a mesma logica do slide.
# ----------------------------------------------------------------------
def calcular_metricas_Erro(y_true, y_pred, naive_forecast=None):
    """
    Parametros:
        y_true (array): Valores reais observados.
        y_pred (array): Valores previstos pelo modelo.
        naive_forecast (array, opcional): Previsoes do modelo naive (para MASE).
                                          Se None, sera calculado internamente.
    Retorna:
        dict: Dicionario com as metricas calculadas.
    """
    # Converte para arrays numpy para evitar problemas com Pandas/Series
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)

    # Garante que os arrays tem o mesmo comprimento
    if len(y_true) != len(y_pred):
        raise ValueError("y_true e y_pred devem ter o mesmo comprimento.")

    # Calculo dos erros individuais
    errors = y_true - y_pred
    absolute_errors = np.abs(errors)
    squared_errors = errors ** 2
    percentage_errors = np.abs(errors) / np.abs(y_true)

    # MAE (Mean Absolute Error) - Erro Absoluto Medio
    mae = np.mean(absolute_errors)

    # MSE (Mean Squared Error) - Erro Quadratico Medio
    mse = np.mean(squared_errors)

    # RMSE (Root Mean Squared Error) - Raiz do Erro Quadratico Medio
    rmse = np.sqrt(mse)

    # MAPE (Mean Absolute Percentage Error) - Erro Percentual Absoluto Medio
    # Pequeno epsilon para evitar divisao por zero
    y_true_non_zero = np.where(y_true == 0, 1e-10, y_true)
    safe_percentage_errors = np.abs(errors) / np.abs(y_true_non_zero)
    mape = np.mean(safe_percentage_errors) * 100  # Convertendo para percentual

    # MASE (Mean Absolute Scaled Error) - Erro Absoluto Medio Escalonado
    if naive_forecast is None:
        # Calcula o modelo naive: y_naive[t] = y_true[t-1]
        naive_forecast = np.roll(y_true, 1)
        # A primeira observacao nao tem um valor anterior, entao descarta-se
        naive_forecast[0] = np.nan

    # Calcula o erro absoluto medio do modelo naive (denominador do MASE)
    naive_errors = y_true - naive_forecast
    naive_mae = np.nanmean(np.abs(naive_errors))

    # Evita divisao por zero no MASE
    if naive_mae == 0:
        mase = np.inf  # Se o modelo naive for perfeito, MASE e infinito
    else:
        mase = np.mean(absolute_errors) / naive_mae

    return {
        'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'MAPE': mape, 'MASE': mase
    }


# ----------------------------------------------------------------------
# Metricas conceituais apresentadas nos slides 9 e 12 (ME e MPE).
# Nao fazem parte do dicionario retornado pela funcao do slide, mas sao
# explicadas no material, entao incluimos como funcao auxiliar para que
# o exemplo numerico da tabela possa ser reproduzido por completo.
# ----------------------------------------------------------------------
def calcular_ME_MPE(y_true, y_pred):
    """ME (Erro Medio) e MPE (Erro Percentual Medio) - dependem do sinal."""
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    errors = y_true - y_pred
    me = np.mean(errors)  # Slide 9: media da diferenca (mostra vies)
    y_true_non_zero = np.where(y_true == 0, 1e-10, y_true)
    mpe = np.mean(errors / y_true_non_zero) * 100  # Slide 12: vies direcional em %
    return me, mpe


if __name__ == "__main__":

    # ------------------------------------------------------------------
    # PARTE 1 - Exemplo pratico do slide (pagina 16)
    # ------------------------------------------------------------------
    print("[PARTE 1] EXEMPLO PRATICO DO SLIDE (pagina 16)\n")

    # Dados de exemplo (substitua pelos seus dados reais e previsoes)
    dados_reais = np.array([120, 135, 148, 165, 180])
    previsoes_modelo = np.array([118, 130, 152, 160, 175])

    # Calcula as metricas
    metricas = calcular_metricas_Erro(dados_reais, previsoes_modelo)

    # Exibe os resultados de forma organizada
    print("Metricas de Erro do Modelo de Previsao:")
    for nome, valor in metricas.items():
        print(f"  {nome}: {valor:.4f}")
    print()

    # ------------------------------------------------------------------
    # PARTE 2 - Validacao com a tabela dos slides 9 a 12
    # Confere se a funcao reproduz os valores calculados a mao no material:
    # ME = -0,76 | MAE = 0,77 | RMSE = 1,46 | MPE = -18,14 | MAPE = 18,24
    # Nos slides: y_true = coluna "Atual", y_pred = coluna "Previsto"
    # ------------------------------------------------------------------
    print("[PARTE 2] VALIDACAO COM A TABELA DOS SLIDES 9 A 12\n")

    previsto = [3.34, 4.18, 3.00, 2.99, 4.51, 5.18, 8.18]
    atual    = [3.00, 4.00, 3.00, 3.00, 4.50, 4.00, 4.50]

    m = calcular_metricas_Erro(atual, previsto)
    me, mpe = calcular_ME_MPE(atual, previsto)

    print("Valor calculado pelo codigo (esperado pelos slides):")
    print(f"  ME:   {me:8.4f}   (slide: -0,76)")
    print(f"  MAE:  {m['MAE']:8.4f}   (slide:  0,77)")
    print(f"  RMSE: {m['RMSE']:8.4f}   (slide:  1,46)")
    print(f"  MPE:  {mpe:8.4f}   (slide: -18,14)")
    print(f"  MAPE: {m['MAPE']:8.4f}   (slide:  18,24)")
    print()

    # ------------------------------------------------------------------
    # PARTE 3 - Pratica: Holdout e Avaliacao de Erro (pagina 17)
    # Base de dados fdeaths (mortes mensais por doencas pulmonares no Reino
    # Unido, 1974-1979). Conjunto de treinamento de 1974 ate 1977 (inclusive)
    # e conjunto de teste de 1978 ate 1979 (inclusive).
    # ------------------------------------------------------------------
    print("[PARTE 3] PRATICA - HOLDOUT COM A BASE fdeaths (pagina 17)\n")

    # fdeaths esta no pacote 'datasets' do R, disponivel via Rdatasets
    url = ("https://raw.githubusercontent.com/vincentarelbundock/"
           "Rdatasets/master/csv/datasets/fdeaths.csv")
    df = pd.read_csv(url)
    serie = pd.Series(
        df['value'].values,
        index=pd.date_range(start='1974-01', periods=len(df), freq='MS')
    )

    # Holdout: divisao em treino e teste preservando a ordem temporal
    treino = serie['1974':'1977']   # 48 meses (4 anos)
    teste = serie['1978':'1979']    # 24 meses (2 anos)
    print(f"Tamanho do treino: {len(treino)} meses (1974-1977)")
    print(f"Tamanho do teste:  {len(teste)} meses (1978-1979)\n")

    # Previsao por um metodo simples: naive sazonal
    # (a previsao de um mes e o valor observado no mesmo mes do ano anterior)
    historico = list(treino.values)
    previsao = []
    for i in range(len(teste)):
        previsao.append(historico[-12])      # mesmo mes, ano anterior
        historico.append(teste.values[i])    # avanca a janela com o real
    previsao = np.array(previsao)

    # Avaliacao da performance com as metricas de erro
    resultado = calcular_metricas_Erro(teste.values, previsao)
    print("Avaliacao da previsao (naive sazonal) no conjunto de teste:")
    for nome, valor in resultado.items():
        print(f"  {nome}: {valor:.4f}")
    print()

    # Grafico do Holdout: treino, teste e previsao
    plt.figure(figsize=(12, 6))
    plt.plot(treino.index, treino.values, color='steelblue', label='Treino (1974-1977)')
    plt.plot(teste.index, teste.values, color='black', label='Teste real (1978-1979)')
    plt.plot(teste.index, previsao, color='red', linestyle='--', label='Previsao (naive sazonal)')
    plt.axvline(treino.index[-1], color='gray', linestyle=':', alpha=0.7)
    plt.title('Holdout - fdeaths (Mortes por Doencas Pulmonares no Reino Unido)',
              fontsize=13, fontweight='bold')
    plt.xlabel('Tempo')
    plt.ylabel('Mortes')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    print("\nFim da execucao\n")
