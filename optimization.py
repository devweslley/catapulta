# optimization.py
# Responsabilidade: dado o modelo ajustado (theta), encontrar a configuração
# (A*, B*, C*, D*, E*) que produz a distância mais próxima de d*.
#
# Usamos dois métodos do scipy.optimize e comparamos os resultados:
#
# 1. scipy.optimize.minimize com método L-BFGS-B
#    → Otimizador LOCAL baseado em gradiente.
#    → Rápido, mas pode ficar preso num mínimo local.
#    → "L-BFGS-B" significa: Limited-memory BFGS with Bounds (suporta limites).
#
# 2. scipy.optimize.differential_evolution
#    → Otimizador GLOBAL, estocástico (usa população de soluções candidatas).
#    → Mais lento, mas explora melhor o espaço de busca.
#    → Bom para funções com múltiplos mínimos locais.

import numpy as np
from scipy.optimize import minimize, differential_evolution

from .fitting import prever  # importamos a função de previsão do módulo fitting


# Limites dos fatores (conforme Tabela 1 do enunciado)
# Formato esperado por scipy: lista de tuplas (min, max) para cada variável
BOUNDS = [
    (156, 176),  # A — release_angle
    (90,  140),  # B — firing_angle
    (211, 290),  # C — cup_elevation
    (100, 200),  # D — pin_elevation
    (100, 200),  # E — bungee_elevation
]


def funcao_objetivo(x: np.ndarray, theta: np.ndarray, d_alvo: float) -> float:
    """
    Função que o otimizador tenta minimizar.

    Queremos que a distância prevista ŷ seja o mais próximo possível de d*.
    Portanto, minimizamos (ŷ - d*)², que é zero quando ŷ = d*.

    Parâmetros
    ----------
    x       : np.ndarray de shape (5,) — configuração candidata [A, B, C, D, E]
    theta   : np.ndarray de shape (21,) — coeficientes do modelo ajustado
    d_alvo  : float — distância-alvo em cm

    Retorno
    -------
    float — valor da função objetivo (quanto menor, mais próximo de d*)
    """

    y_estimado = prever(x, theta)[0]  # [0] porque prever retorna array 1D
    return (y_estimado - d_alvo) ** 2  # erro ao quadrado


def otimizar_local(theta: np.ndarray, d_alvo: float,
                   ponto_inicial: np.ndarray = None) -> dict:
    """
    Otimização LOCAL com scipy.optimize.minimize (método L-BFGS-B).

    O otimizador começa em um ponto inicial e percorre o espaço de busca
    seguindo o gradiente da função objetivo até encontrar um mínimo local.

    Parâmetros
    ----------
    theta          : coeficientes do modelo ajustado
    d_alvo         : distância-alvo em cm
    ponto_inicial  : np.ndarray de shape (5,) — ponto de partida.
                     Se None, usa o centro dos bounds.

    Retorno
    -------
    dict com a configuração ótima e a distância prevista.
    """

    # Se não informado, começa no centro do espaço de busca
    if ponto_inicial is None:
        ponto_inicial = np.array([
            (b[0] + b[1]) / 2 for b in BOUNDS
        ])

    # Chamar o minimize do scipy
    # args=(theta, d_alvo) passa os parâmetros extras para funcao_objetivo
    resultado = minimize(
        fun=funcao_objetivo,          # função a minimizar
        x0=ponto_inicial,             # ponto de partida
        args=(theta, d_alvo),         # argumentos extras da função
        method="L-BFGS-B",            # método que suporta bounds
        bounds=BOUNDS,                # limites de cada variável
        options={"maxiter": 1000,     # máximo de iterações
                 "ftol": 1e-12}       # tolerância de convergência
    )

    # Previsão com a configuração encontrada
    y_previsto = prever(resultado.x, theta)[0]

    return {
        "metodo":         "L-BFGS-B (local)",
        "configuracao":   resultado.x,              # [A*, B*, C*, D*, E*]
        "distancia_prev": round(float(y_previsto), 4),
        "erro_alvo":      round(abs(float(y_previsto) - d_alvo), 4),
        "convergiu":      resultado.success,
        "mensagem":       resultado.message,
        "n_iteracoes":    resultado.nit,
    }


def otimizar_global(theta: np.ndarray, d_alvo: float,
                    seed: int = 42) -> dict:
    """
    Otimização GLOBAL com scipy.optimize.differential_evolution.

    O algoritmo mantém uma população de soluções candidatas que evoluem
    ao longo das iterações, explorando amplamente o espaço de busca.
    É mais robusto para funções com múltiplos mínimos locais.

    Parâmetros
    ----------
    theta  : coeficientes do modelo ajustado
    d_alvo : distância-alvo em cm
    seed   : semente aleatória para reprodutibilidade

    Retorno
    -------
    dict com a configuração ótima e a distância prevista.
    """

    resultado = differential_evolution(
        func=funcao_objetivo,   # função a minimizar
        bounds=BOUNDS,          # limites de cada variável
        args=(theta, d_alvo),   # argumentos extras
        seed=seed,              # semente para reprodutibilidade
        maxiter=2000,           # máximo de gerações
        tol=1e-10,              # tolerância de convergência
        popsize=20,             # tamanho da população (20 × 5 variáveis = 100 indivíduos)
        mutation=(0.5, 1.0),    # fator de mutação
        recombination=0.9,      # probabilidade de recombinação (crossover)
        polish=True,            # refinamento local no final (L-BFGS-B)
    )

    y_previsto = prever(resultado.x, theta)[0]

    return {
        "metodo":         "Differential Evolution (global)",
        "configuracao":   resultado.x,
        "distancia_prev": round(float(y_previsto), 4),
        "erro_alvo":      round(abs(float(y_previsto) - d_alvo), 4),
        "convergiu":      resultado.success,
        "mensagem":       resultado.message,
        "n_iteracoes":    resultado.nit,
    }


def comparar_metodos(theta: np.ndarray, d_alvo: float) -> dict:
    """
    Roda ambos os otimizadores e retorna uma comparação lado a lado.

    Parâmetros
    ----------
    theta  : coeficientes do modelo ajustado
    d_alvo : distância-alvo em cm

    Retorno
    -------
    dict com os resultados de ambos os métodos e qual foi o melhor.
    """

    print(f"\n--- Otimização para d* = {d_alvo} cm ---")

    print("\n[1/2] Rodando L-BFGS-B (local)...")
    res_local = otimizar_local(theta, d_alvo)
    print(f"      Distância prevista: {res_local['distancia_prev']} cm "
          f"(erro: {res_local['erro_alvo']} cm)")

    print("\n[2/2] Rodando Differential Evolution (global)...")
    res_global = otimizar_global(theta, d_alvo)
    print(f"      Distância prevista: {res_global['distancia_prev']} cm "
          f"(erro: {res_global['erro_alvo']} cm)")

    # Decidir qual foi melhor pelo menor erro absoluto em relação ao alvo
    melhor = "local" if res_local["erro_alvo"] <= res_global["erro_alvo"] else "global"

    print(f"\n[Resultado] Melhor método: {melhor.upper()}")

    return {
        "local":  res_local,
        "global": res_global,
        "melhor": melhor,
    }
