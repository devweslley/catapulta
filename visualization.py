# visualization.py
# Responsabilidade: gerar todos os gráficos do projeto.
# Cada função produz um gráfico independente e o salva como PNG,
# além de exibi-lo na tela (ou no notebook).
#
# Pacotes usados: matplotlib (base), seaborn (estilo e heatmaps).

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configuração global de estilo: deixa os gráficos mais limpos
sns.set_theme(style="whitegrid", palette="muted")


# ── Nomes amigáveis para os eixos dos gráficos ──────────────────────────────
NOMES = {
    "release_angle":    "A — Release Angle (°)",
    "firing_angle":     "B — Firing Angle (°)",
    "cup_elevation":    "C — Cup Elevation (mm)",
    "pin_elevation":    "D — Pin Elevation (mm)",
    "bungee_elevation": "E — Bungee Elevation (mm)",
    "distancia":        "Distância (cm)",
}


def grafico_distribuicao(df: pd.DataFrame, salvar: str = None) -> None:
    """
    Histogramas de todas as variáveis numéricas (EDA — análise exploratória).

    Mostra a distribuição de cada variável para entender os dados antes de modelar.

    Parâmetros
    ----------
    df     : DataFrame com os dados
    salvar : caminho do arquivo PNG para salvar (opcional)
    """

    colunas = ["release_angle", "firing_angle", "cup_elevation",
               "pin_elevation", "bungee_elevation", "distancia"]

    # Cria uma grade de 2 linhas × 3 colunas de subplots
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.flatten()  # transforma em lista 1D para iterar facilmente

    for i, col in enumerate(colunas):
        axes[i].hist(df[col], bins=20, color="steelblue", edgecolor="white")
        axes[i].set_title(NOMES.get(col, col), fontsize=11)
        axes[i].set_xlabel("Valor")
        axes[i].set_ylabel("Frequência")

    fig.suptitle("Distribuição das Variáveis", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if salvar:
        plt.savefig(salvar, dpi=150, bbox_inches="tight")
        print(f"[OK] Gráfico salvo em: {salvar}")

    plt.show()


def grafico_correlacao(df: pd.DataFrame, salvar: str = None) -> None:
    """
    Mapa de calor (heatmap) da correlação entre os fatores e a distância.

    Correlação de Pearson varia de -1 a 1:
      +1 = relação linear positiva perfeita
       0 = sem relação linear
      -1 = relação linear negativa perfeita

    Parâmetros
    ----------
    df     : DataFrame com os dados
    salvar : caminho do arquivo PNG para salvar (opcional)
    """

    colunas = ["release_angle", "firing_angle", "cup_elevation",
               "pin_elevation", "bungee_elevation", "distancia"]

    # Renomear para rótulos curtos no gráfico
    labels = ["A", "B", "C", "D", "E", "Y"]
    corr = df[colunas].corr()
    corr.index   = labels
    corr.columns = labels

    fig, ax = plt.subplots(figsize=(7, 6))

    # annot=True: mostra o valor de cada célula
    # fmt=".2f":  formata como float com 2 casas decimais
    # cmap:       paleta de cores divergente (vermelho=negativo, azul=positivo)
    sns.heatmap(
        corr, annot=True, fmt=".2f",
        cmap="RdBu_r", center=0,
        vmin=-1, vmax=1,
        ax=ax, square=True, linewidths=0.5
    )

    ax.set_title("Mapa de Correlação entre Fatores e Distância", fontsize=13)
    plt.tight_layout()

    if salvar:
        plt.savefig(salvar, dpi=150, bbox_inches="tight")
        print(f"[OK] Gráfico salvo em: {salvar}")

    plt.show()


def grafico_residuos(y_real: np.ndarray, y_pred: np.ndarray,
                     salvar: str = None) -> None:
    """
    Dois gráficos de diagnóstico do ajuste:
      1. Valores reais vs. previstos (quanto mais perto da diagonal, melhor).
      2. Resíduos vs. valores previstos (deve ser aleatório em torno de 0).

    Parâmetros
    ----------
    y_real : distâncias observadas
    y_pred : distâncias previstas pelo modelo
    salvar : caminho do arquivo PNG para salvar (opcional)
    """

    residuos = y_real - y_pred  # erro de cada observação

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Gráfico 1: Real vs. Previsto ──────────────────────────────────────
    ax = axes[0]
    ax.scatter(y_pred, y_real, alpha=0.7, color="steelblue", edgecolors="white")

    # Linha diagonal perfeita (y_real == y_pred)
    lim_min = min(y_real.min(), y_pred.min()) - 5
    lim_max = max(y_real.max(), y_pred.max()) + 5
    ax.plot([lim_min, lim_max], [lim_min, lim_max],
            color="red", linestyle="--", label="Linha perfeita")

    ax.set_xlabel("Distância Prevista (cm)")
    ax.set_ylabel("Distância Real (cm)")
    ax.set_title("Real vs. Previsto")
    ax.legend()

    # ── Gráfico 2: Resíduos vs. Previsto ──────────────────────────────────
    ax = axes[1]
    ax.scatter(y_pred, residuos, alpha=0.7, color="darkorange", edgecolors="white")
    ax.axhline(y=0, color="red", linestyle="--", label="Resíduo = 0")

    ax.set_xlabel("Distância Prevista (cm)")
    ax.set_ylabel("Resíduo (Real − Previsto) (cm)")
    ax.set_title("Resíduos vs. Previsto")
    ax.legend()

    fig.suptitle("Diagnóstico do Ajuste do Modelo", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if salvar:
        plt.savefig(salvar, dpi=150, bbox_inches="tight")
        print(f"[OK] Gráfico salvo em: {salvar}")

    plt.show()


def grafico_superficie_2d(theta: np.ndarray, fator_x: int, fator_y: int,
                          valores_fixos: np.ndarray, d_alvo: float,
                          ponto_otimo: np.ndarray = None,
                          salvar: str = None) -> None:
    """
    Corte 2D da superfície do modelo: varia dois fatores, fixa os outros três.

    Útil para visualizar como o modelo responde a variações em dois fatores
    enquanto os demais estão fixos em um valor (ex: no ponto ótimo).

    Parâmetros
    ----------
    theta        : coeficientes do modelo
    fator_x      : índice do fator no eixo X (0=A, 1=B, 2=C, 3=D, 4=E)
    fator_y      : índice do fator no eixo Y (0=A, 1=B, 2=C, 3=D, 4=E)
    valores_fixos: np.ndarray de shape (5,) — valores dos fatores fixos
    d_alvo       : distância-alvo (linha de referência)
    ponto_otimo  : np.ndarray de shape (5,) — ponto ótimo encontrado (opcional)
    salvar       : caminho do arquivo PNG para salvar (opcional)
    """

    from .fitting import prever  # importação local para evitar circularidade
    from .optimization import BOUNDS

    # Criar grade de valores para os dois fatores escolhidos
    n_pts = 50  # resolução da grade (50×50 = 2500 pontos)
    valores_x = np.linspace(BOUNDS[fator_x][0], BOUNDS[fator_x][1], n_pts)
    valores_y = np.linspace(BOUNDS[fator_y][0], BOUNDS[fator_y][1], n_pts)

    # meshgrid cria duas matrizes (n_pts × n_pts) com todas as combinações
    gx, gy = np.meshgrid(valores_x, valores_y)

    # Para cada ponto da grade, montar o vetor [A, B, C, D, E]
    # mantendo os outros 3 fatores fixos
    n = n_pts * n_pts
    X_grade = np.tile(valores_fixos, (n, 1))  # repete valores_fixos n vezes
    X_grade[:, fator_x] = gx.ravel()          # substitui o fator X
    X_grade[:, fator_y] = gy.ravel()          # substitui o fator Y

    # Calcular previsões para toda a grade
    z = prever(X_grade, theta).reshape(n_pts, n_pts)

    # ── Plotar ────────────────────────────────────────────────────────────
    nomes_fatores = ["A", "B", "C", "D", "E"]
    fig, ax = plt.subplots(figsize=(8, 6))

    # Mapa de cores preenchido
    contorno = ax.contourf(gx, gy, z, levels=30, cmap="RdYlGn")
    plt.colorbar(contorno, ax=ax, label="Distância Prevista (cm)")

    # Linha de contorno para a distância-alvo
    ax.contour(gx, gy, z, levels=[d_alvo], colors="blue",
               linewidths=2, linestyles="--")

    # Marcar o ponto ótimo no gráfico
    if ponto_otimo is not None:
        ax.scatter(ponto_otimo[fator_x], ponto_otimo[fator_y],
                   color="blue", s=150, zorder=5,
                   marker="*", label=f"Ponto ótimo (d*={d_alvo} cm)")
        ax.legend()

    ax.set_xlabel(f"Fator {nomes_fatores[fator_x]}")
    ax.set_ylabel(f"Fator {nomes_fatores[fator_y]}")
    ax.set_title(f"Superfície do Modelo — Fatores "
                 f"{nomes_fatores[fator_x]} × {nomes_fatores[fator_y]}\n"
                 f"(demais fatores fixos; linha azul = d* = {d_alvo} cm)")

    plt.tight_layout()

    if salvar:
        plt.savefig(salvar, dpi=150, bbox_inches="tight")
        print(f"[OK] Gráfico salvo em: {salvar}")

    plt.show()


def grafico_comparacao_metodos(res_local: dict, res_global: dict,
                               d_alvo: float, salvar: str = None) -> None:
    """
    Gráfico de barras comparando os dois métodos de otimização.

    Mostra a distância prevista por cada método e a linha da distância-alvo.

    Parâmetros
    ----------
    res_local  : dict retornado por otimizar_local()
    res_global : dict retornado por otimizar_global()
    d_alvo     : distância-alvo em cm
    salvar     : caminho do arquivo PNG para salvar (opcional)
    """

    metodos   = ["L-BFGS-B\n(local)", "Differential\nEvolution (global)"]
    distancias = [res_local["distancia_prev"], res_global["distancia_prev"]]
    erros      = [res_local["erro_alvo"],      res_global["erro_alvo"]]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # ── Gráfico 1: Distância prevista vs. alvo ────────────────────────────
    ax = axes[0]
    cores = ["steelblue", "darkorange"]
    bars = ax.bar(metodos, distancias, color=cores, edgecolor="white", width=0.5)

    # Linha horizontal da distância-alvo
    ax.axhline(d_alvo, color="red", linestyle="--", linewidth=2,
               label=f"d* = {d_alvo} cm")

    # Valor numérico em cima de cada barra
    for bar, val in zip(bars, distancias):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                f"{val:.1f}", ha="center", fontsize=11, fontweight="bold")

    ax.set_ylabel("Distância Prevista (cm)")
    ax.set_title("Distância Prevista por Método")
    ax.legend()

    # ── Gráfico 2: Erro absoluto em relação ao alvo ───────────────────────
    ax = axes[1]
    bars2 = ax.bar(metodos, erros, color=cores, edgecolor="white", width=0.5)

    for bar, val in zip(bars2, erros):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.05,
                f"{val:.2f}", ha="center", fontsize=11)

    ax.set_ylabel("Erro Absoluto (cm)")
    ax.set_title("Erro em Relação a d*")

    fig.suptitle("Comparação dos Métodos de Otimização", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if salvar:
        plt.savefig(salvar, dpi=150, bbox_inches="tight")
        print(f"[OK] Gráfico salvo em: {salvar}")

    plt.show()


def grafico_validacao_cruzada(resultado_cv: dict, salvar: str = None) -> None:
    """
    Visualiza os resultados da validação cruzada K-Fold.

    Mostra R² e RMSE por fold, com a média e o desvio padrão.

    Parâmetros
    ----------
    resultado_cv : dict retornado por validacao_cruzada_kfold()
    salvar       : caminho do arquivo PNG para salvar (opcional)
    """

    k = len(resultado_cv["r2_por_fold"])
    folds = [f"Fold {i+1}" for i in range(k)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ── R² por fold ───────────────────────────────────────────────────────
    ax = axes[0]
    ax.bar(folds, resultado_cv["r2_por_fold"],
           color="steelblue", edgecolor="white")
    ax.axhline(resultado_cv["r2_medio"], color="red", linestyle="--",
               label=f"Média = {resultado_cv['r2_medio']:.4f}")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("R²")
    ax.set_title("R² por Fold")
    ax.legend()

    # ── RMSE por fold ─────────────────────────────────────────────────────
    ax = axes[1]
    ax.bar(folds, resultado_cv["rmse_por_fold"],
           color="darkorange", edgecolor="white")
    ax.axhline(resultado_cv["rmse_medio"], color="red", linestyle="--",
               label=f"Média = {resultado_cv['rmse_medio']:.2f} cm")
    ax.set_ylabel("RMSE (cm)")
    ax.set_title("RMSE por Fold")
    ax.legend()

    fig.suptitle("Validação Cruzada 5-Fold", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if salvar:
        plt.savefig(salvar, dpi=150, bbox_inches="tight")
        print(f"[OK] Gráfico salvo em: {salvar}")

    plt.show()
