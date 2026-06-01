import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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
    # dtype=float necessario para poder atribuir np.nan ao naive_forecast[0]
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)

    if len(y_true) != len(y_pred):
        raise ValueError("y_true e y_pred devem ter o mesmo comprimento.")

    errors = y_true - y_pred
    absolute_errors = np.abs(errors)
    squared_errors = errors ** 2

    mae = np.mean(absolute_errors)
    mse = np.mean(squared_errors)
    rmse = np.sqrt(mse)

    y_true_non_zero = np.where(y_true == 0, 1e-10, y_true)
    safe_percentage_errors = np.abs(errors) / np.abs(y_true_non_zero)
    mape = np.mean(safe_percentage_errors) * 100

    if naive_forecast is None:
        naive_forecast = np.roll(y_true, 1)
        naive_forecast[0] = np.nan

    naive_errors = y_true - naive_forecast
    naive_mae = np.nanmean(np.abs(naive_errors))

    if naive_mae == 0:
        mase = np.inf
    else:
        mase = np.mean(absolute_errors) / naive_mae

    return {
        'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'MAPE': mape, 'MASE': mase
    }


def calcular_ME_MPE(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    errors = y_true - y_pred
    me = np.mean(errors)
    y_true_non_zero = np.where(y_true == 0, 1e-10, y_true)
    mpe = np.mean(errors / y_true_non_zero) * 100
    return me, mpe


if __name__ == "__main__":

    print("Exemplo pratico - pagina 16\n")

    dados_reais = np.array([120, 135, 148, 165, 180])
    previsoes_modelo = np.array([118, 130, 152, 160, 175])

    metricas = calcular_metricas_Erro(dados_reais, previsoes_modelo)

    print("Metricas de Erro do Modelo de Previsao:")
    for nome, valor in metricas.items():
        print(f"  {nome}: {valor:.4f}")
    print()

    print("Validacao com a tabela dos slides 9 a 12\n")

    previsto = [3.34, 4.18, 3.00, 2.99, 4.51, 5.18, 8.18]
    atual    = [3.00, 4.00, 3.00, 3.00, 4.50, 4.00, 4.50]

    m = calcular_metricas_Erro(atual, previsto)
    me, mpe = calcular_ME_MPE(atual, previsto)

    print(f"  ME:   {me:.4f}")
    print(f"  MAE:  {m['MAE']:.4f}")
    print(f"  RMSE: {m['RMSE']:.4f}")
    print(f"  MPE:  {mpe:.4f}")
    print(f"  MAPE: {m['MAPE']:.4f}")
    print()

    print("Holdout com fdeaths (pagina 17)\n")

    url = ("https://raw.githubusercontent.com/vincentarelbundock/"
           "Rdatasets/master/csv/datasets/fdeaths.csv")
    df = pd.read_csv(url)
    serie = pd.Series(
        df['value'].values,
        index=pd.date_range(start='1974-01', periods=len(df), freq='MS')
    )

    treino = serie['1974':'1977']
    teste = serie['1978':'1979']
    print(f"Tamanho do treino: {len(treino)} meses (1974-1977)")
    print(f"Tamanho do teste:  {len(teste)} meses (1978-1979)\n")

    historico = list(treino.values)
    previsao = []
    for i in range(len(teste)):
        previsao.append(historico[-12])
        historico.append(teste.values[i])
    previsao = np.array(previsao)

    resultado = calcular_metricas_Erro(teste.values, previsao)
    print("Avaliacao da previsao (naive sazonal) no conjunto de teste:")
    for nome, valor in resultado.items():
        print(f"  {nome}: {valor:.4f}")
    print()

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

