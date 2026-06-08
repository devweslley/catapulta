# fitting.py
# Responsabilidade: construir a matriz de features do modelo polinomial de 2ª ordem
# e estimar os parâmetros via mínimos quadrados (numpy.linalg.lstsq).
#
# Por que polinômio de 2ª ordem?
# Um modelo linear simples (Y = a0 + a1*A + a2*B + ...) não captura interações
# entre os fatores. O modelo de 2ª ordem adiciona:
#   - termos quadráticos: A², B², C², D², E²
#   - termos cruzados:    A*B, A*C, A*D, A*E, B*C, B*D, B*E, C*D, C*E, D*E
# Isso permite que o modelo aprenda, por exemplo, que A e E juntos têm efeito
# maior do que a soma dos efeitos individuais.

import numpy as np


def construir_matriz_features(X: np.ndarray) -> np.ndarray:
    """
    Constrói a matriz de features para um modelo polinomial de 2ª ordem.

    Para cada linha [A, B, C, D, E], gera o vetor:
    [1, A, B, C, D, E, A², B², C², D², E², A*B, A*C, A*D, A*E,
                                             B*C, B*D, B*E, C*D, C*E, D*E]
    Total: 1 + 5 + 5 + 10 = 21 features.

    Parâmetros
    ----------
    X : np.ndarray de shape (n_amostras, 5)
        Matriz com os 5 fatores: release_angle, firing_angle,
        cup_elevation, pin_elevation, bungee_elevation.

    Retorno
    -------
    np.ndarray de shape (n_amostras, 21)
        Matriz de features expandida.
    """

    n = X.shape[0]  # número de linhas (observações)

    # --- Termos de 1ª ordem (os próprios fatores) ---
    # np.ones cria uma coluna de 1s para o intercepto (termo constante a0)
    intercepto = np.ones((n, 1))          # coluna de 1s

    termos_lineares = X                   # shape (n, 5): A, B, C, D, E

    # --- Termos quadráticos (cada fator ao quadrado) ---
    termos_quadraticos = X ** 2           # shape (n, 5): A², B², C², D², E²

    # --- Termos cruzados (produto entre pares de fatores) ---
    # Iteramos sobre todos os pares (i, j) com i < j para não repetir
    termos_cruzados = []
    n_fatores = X.shape[1]  # 5
    for i in range(n_fatores):
        for j in range(i + 1, n_fatores):
            # Produto coluna i com coluna j, mantendo shape (n, 1) para poder empilhar
            produto = (X[:, i] * X[:, j]).reshape(-1, 1)
            termos_cruzados.append(produto)

    # np.hstack junta tudo horizontalmente: (n,1), (n,5), (n,5), (n,10) → (n,21)
    matriz = np.hstack(
        [intercepto, termos_lineares, termos_quadraticos] + termos_cruzados
    )

    return matriz


def ajustar_minimos_quadrados(X: np.ndarray, y: np.ndarray):
    """
    Estima os parâmetros θ do modelo via mínimos quadrados (numpy.linalg.lstsq).

    O problema: minimizar ||Φθ - y||²
    onde Φ é a matriz de features construída por construir_matriz_features().

    numpy.linalg.lstsq resolve isso diretamente usando decomposição SVD,
    que é numericamente estável mesmo quando as colunas são correlacionadas.

    Parâmetros
    ----------
    X : np.ndarray de shape (n_amostras, 5)
        Fatores de entrada (não a matriz de features — a expansão é feita aqui).
    y : np.ndarray de shape (n_amostras,)
        Distâncias observadas.

    Retorno
    -------
    theta : np.ndarray de shape (21,)
        Vetor de coeficientes estimados.
    Phi   : np.ndarray de shape (n_amostras, 21)
        Matriz de features usada no ajuste (guardamos para calcular resíduos depois).
    """

    # 1. Expandir X para a matriz de features do modelo de 2ª ordem
    Phi = construir_matriz_features(X)

    # 2. Resolver o sistema pelo método dos mínimos quadrados
    #    rcond=None suprime um aviso de versão do numpy
    #    lstsq retorna: (coeficientes, resíduos, rank, valores_singulares)
    #    Usamos _ para ignorar os valores que não precisamos agora
    theta, _, rank, _ = np.linalg.lstsq(Phi, y, rcond=None)

    print(f"[OK] Modelo ajustado. {Phi.shape[1]} coeficientes estimados. "
          f"Rank da matriz: {rank}.")

    return theta, Phi


def prever(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """
    Calcula a distância prevista pelo modelo para novas configurações.

    Parâmetros
    ----------
    X     : np.ndarray de shape (n, 5) ou (5,) para uma única configuração
    theta : np.ndarray de shape (21,) — coeficientes do modelo ajustado

    Retorno
    -------
    np.ndarray com as previsões (ou float se entrada for 1D)
    """

    # Garantir que X seja sempre 2D (n_amostras, 5)
    X = np.atleast_2d(X)

    Phi = construir_matriz_features(X)  # expande para 21 features

    # Previsão: multiplicação matricial Φ · θ
    y_pred = Phi @ theta  # shape (n,)

    return y_pred


def calcular_metricas(y_real: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calcula R² e RMSE para avaliar a qualidade do ajuste.

    R² (coeficiente de determinação): varia de 0 a 1.
        R² = 1 → modelo perfeito.
        R² = 0 → modelo não melhor que a média.

    RMSE (raiz do erro quadrático médio): erro médio em cm.
        Quanto menor, melhor.

    Parâmetros
    ----------
    y_real : np.ndarray — distâncias observadas
    y_pred : np.ndarray — distâncias previstas pelo modelo

    Retorno
    -------
    dict com "r2" e "rmse"
    """

    # Resíduos: diferença entre real e previsto
    residuos = y_real - y_pred

    # Soma dos quadrados dos resíduos (SS_res)
    ss_res = np.sum(residuos ** 2)

    # Soma dos quadrados totais (SS_tot): variação em torno da média
    ss_tot = np.sum((y_real - np.mean(y_real)) ** 2)

    # R² = 1 - SS_res / SS_tot
    r2 = 1 - (ss_res / ss_tot)

    # RMSE = raiz da média dos quadrados dos resíduos
    rmse = np.sqrt(np.mean(residuos ** 2))

    return {"r2": round(float(r2), 4), "rmse": round(float(rmse), 4)}


def validacao_cruzada_kfold(X: np.ndarray, y: np.ndarray, k: int = 5) -> dict:
    """
    Realiza validação cruzada K-Fold manualmente, sem sklearn.

    A ideia: divide os dados em k partes (folds). Em cada rodada,
    usa k-1 partes para treinar e 1 parte para testar. Repete k vezes.
    Isso dá uma estimativa mais robusta do desempenho real do modelo.

    Parâmetros
    ----------
    X : np.ndarray de shape (n, 5)
    y : np.ndarray de shape (n,)
    k : int — número de folds (padrão: 5)

    Retorno
    -------
    dict com listas de "r2_por_fold" e "rmse_por_fold", e as médias.
    """

    n = len(y)

    # Criar índices embaralhados aleatoriamente para evitar viés de ordenação
    np.random.seed(42)  # semente fixa → resultados reproduzíveis
    indices = np.random.permutation(n)

    # Dividir os índices em k grupos (folds) de tamanho aproximadamente igual
    folds = np.array_split(indices, k)

    r2_lista   = []
    rmse_lista = []

    for i in range(k):
        # Índices de teste: fold atual
        idx_teste = folds[i]

        # Índices de treino: todos os outros folds concatenados
        idx_treino = np.concatenate([folds[j] for j in range(k) if j != i])

        # Separar treino e teste
        X_treino, y_treino = X[idx_treino], y[idx_treino]
        X_teste,  y_teste  = X[idx_teste],  y[idx_teste]

        # Treinar modelo no conjunto de treino
        theta_fold, _ = ajustar_minimos_quadrados(X_treino, y_treino)

        # Avaliar no conjunto de teste (dados que o modelo não viu)
        y_pred_teste = prever(X_teste, theta_fold)
        metricas = calcular_metricas(y_teste, y_pred_teste)

        r2_lista.append(metricas["r2"])
        rmse_lista.append(metricas["rmse"])

        print(f"  Fold {i+1}/{k} → R²={metricas['r2']:.4f}, RMSE={metricas['rmse']:.2f} cm")

    return {
        "r2_por_fold":   r2_lista,
        "rmse_por_fold": rmse_lista,
        "r2_medio":      round(float(np.mean(r2_lista)),   4),
        "rmse_medio":    round(float(np.mean(rmse_lista)), 4),
        "r2_desvio":     round(float(np.std(r2_lista)),    4),
        "rmse_desvio":   round(float(np.std(rmse_lista)),  4),
    }
