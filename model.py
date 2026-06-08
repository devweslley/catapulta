# model.py
# Responsabilidade: classe principal que ORQUESTRA todos os módulos.
# A classe Catapulta encapsula o fluxo completo:
#   carregar dados → ajustar modelo → avaliar → otimizar → visualizar
#
# Conceitos de POO aplicados (conforme Aula 7):
#   - __init__    : construtor (inicializa atributos)
#   - _atributos  : atributos "protegidos" (convenção: prefixo _)
#   - @property   : expõe atributo protegido com lógica de validação
#   - __repr__    : representação técnica do objeto
#   - __str__     : representação legível do objeto

import numpy as np
import pandas as pd

# Importações dos outros módulos do pacote (importação relativa com ponto)
from .data_loader   import carregar_csv, resumo_exploratório
from .fitting       import (ajustar_minimos_quadrados, prever,
                            calcular_metricas, validacao_cruzada_kfold)
from .optimization  import comparar_metodos, BOUNDS
from .visualization import (grafico_distribuicao, grafico_correlacao,
                            grafico_residuos, grafico_superficie_2d,
                            grafico_comparacao_metodos,
                            grafico_validacao_cruzada)


class Catapulta:
    """
    Classe principal do projeto: ajuste de curvas e otimização da catapulta.

    Encapsula todo o fluxo de trabalho:
      1. Carregamento e validação dos dados (data_loader)
      2. Análise exploratória (data_loader + visualization)
      3. Ajuste do modelo polinomial de 2ª ordem (fitting)
      4. Avaliação do ajuste: R², RMSE, resíduos (fitting)
      5. Otimização restrita: local (L-BFGS-B) e global (DE) (optimization)
      6. Validação cruzada 5-fold (fitting)

    Parâmetros do construtor
    ------------------------
    csv_path : str   — caminho para o arquivo catapulta_doe.csv
    target   : float — distância-alvo d* em cm (fornecida pelo professor)

    Exemplo de uso
    --------------
    >>> cat = Catapulta("data/catapulta_doe.csv", target=200.0)
    >>> cat.carregar_dados()
    >>> cat.ajustar_modelo()
    >>> cat.otimizar()
    """

    def __init__(self, csv_path: str, target: float) -> None:
        """
        Construtor: define os atributos iniciais do objeto.
        Os atributos que ainda não têm valor recebem None e serão
        preenchidos pelos métodos subsequentes.
        """

        # Atributos públicos (diretamente acessíveis)
        self.csv_path = csv_path       # caminho do arquivo de dados
        self.target   = target         # distância-alvo d*

        # Atributos protegidos (prefixo _ = "uso interno da classe")
        # Serão preenchidos pelos métodos carregar_dados() e ajustar_modelo()
        self._df         = None   # DataFrame com os dados brutos
        self._X          = None   # matriz de features de entrada (n, 5)
        self._y          = None   # vetor de saídas observadas (n,)
        self._theta      = None   # coeficientes do modelo ajustado (21,)
        self._metricas   = None   # dict com R² e RMSE
        self._resultado_otim = None  # dict com resultado da otimização

    # ── @property: acesso controlado a atributos protegidos ──────────────
    # @property transforma um método em "getter" — permite acessar como
    # cat.parametros em vez de cat._theta, e adiciona validação.

    @property
    def parametros(self) -> np.ndarray:
        """Coeficientes do modelo ajustado. Requer ajustar_modelo() antes."""
        if self._theta is None:
            raise RuntimeError(
                "Modelo ainda não ajustado. Chame ajustar_modelo() primeiro."
            )
        return self._theta

    @property
    def dados(self) -> pd.DataFrame:
        """DataFrame com os dados carregados. Requer carregar_dados() antes."""
        if self._df is None:
            raise RuntimeError(
                "Dados não carregados. Chame carregar_dados() primeiro."
            )
        return self._df

    # ── Métodos principais ────────────────────────────────────────────────

    def carregar_dados(self) -> pd.DataFrame:
        """
        Lê o CSV, valida e armazena os dados.
        Também separa X (fatores) e y (distância) como arrays numpy.

        Retorno
        -------
        pd.DataFrame com os dados.
        """

        # Delegar para data_loader.py
        self._df = carregar_csv(self.csv_path)

        # Colunas dos fatores de entrada (A, B, C, D, E)
        colunas_X = ["release_angle", "firing_angle", "cup_elevation",
                     "pin_elevation", "bungee_elevation"]

        # Converter para arrays numpy (fitting.py trabalha com numpy, não pandas)
        self._X = self._df[colunas_X].values.astype(float)
        self._y = self._df["distancia"].values.astype(float)

        return self._df

    def analise_exploratoria(self) -> dict:
        """
        Exibe estatísticas descritivas e a matriz de correlação.

        Retorno
        -------
        dict com "shape", "describe" e "correlacao".
        """

        if self._df is None:
            raise RuntimeError("Chame carregar_dados() primeiro.")

        resultado = resumo_exploratório(self._df)

        print("\n=== ANÁLISE EXPLORATÓRIA ===")
        print(f"\nDimensões do dataset: {resultado['shape'][0]} linhas × "
              f"{resultado['shape'][1]} colunas")
        print("\n--- Estatísticas Descritivas ---")
        print(resultado["describe"].to_string())
        print("\n--- Matriz de Correlação ---")
        print(resultado["correlacao"].to_string())

        return resultado

    def ajustar_modelo(self) -> None:
        """
        Constrói o modelo polinomial de 2ª ordem e estima os coeficientes
        via mínimos quadrados (numpy.linalg.lstsq).

        Após esse método, self._theta e self._metricas estão preenchidos.
        """

        if self._X is None:
            raise RuntimeError("Chame carregar_dados() primeiro.")

        print("\n=== AJUSTE DO MODELO ===")

        # 1. Estimar os coeficientes θ
        self._theta, Phi = ajustar_minimos_quadrados(self._X, self._y)

        # 2. Calcular previsões no próprio conjunto de treino
        y_pred = Phi @ self._theta  # Φ · θ (mais rápido do que chamar prever())

        # 3. Calcular métricas
        self._metricas = calcular_metricas(self._y, y_pred)

        print(f"\n   R²   = {self._metricas['r2']:.4f}  "
              f"(1.0 = perfeito, 0.0 = não melhor que a média)")
        print(f"   RMSE = {self._metricas['rmse']:.2f} cm  "
              f"(erro médio por observação)")

    def prever(self, x: np.ndarray) -> float:
        """
        Calcula a distância prevista pelo modelo para uma configuração x.

        Parâmetros
        ----------
        x : np.ndarray de shape (5,) — [A, B, C, D, E]

        Retorno
        -------
        float — distância prevista em cm.

        Exemplo
        -------
        >>> cat.prever([166, 115, 250, 150, 150])
        """

        return float(prever(x, self.parametros)[0])

    def avaliar_ajuste(self) -> dict:
        """
        Retorna as métricas de qualidade do ajuste (R² e RMSE).

        Retorno
        -------
        dict com "r2" e "rmse".
        """

        if self._metricas is None:
            raise RuntimeError("Chame ajustar_modelo() primeiro.")

        return self._metricas

    def otimizar(self, metodo: str = "ambos") -> dict:
        """
        Encontra a configuração (A*, B*, C*, D*, E*) que minimiza
        |ŷ - d*|, respeitando os limites de cada fator.

        Parâmetros
        ----------
        metodo : str — "local", "global" ou "ambos" (padrão).

        Retorno
        -------
        dict com o resultado da otimização.
        """

        print(f"\n=== OTIMIZAÇÃO (alvo: {self.target} cm) ===")

        # Roda os dois métodos e compara
        self._resultado_otim = comparar_metodos(self.parametros, self.target)

        # Exibir a configuração recomendada
        melhor_key = self._resultado_otim["melhor"]
        melhor     = self._resultado_otim[melhor_key]
        cfg        = melhor["configuracao"]

        print(f"\n=== RESULTADO FINAL ===")
        print(f"  Método vencedor : {melhor['metodo']}")
        print(f"  Distância prevista: {melhor['distancia_prev']} cm")
        print(f"  Erro em relação a d*={self.target} cm: {melhor['erro_alvo']} cm")
        print(f"\n  Configuração ótima:")
        nomes = ["A (release_angle)", "B (firing_angle)", "C (cup_elevation)",
                 "D (pin_elevation)", "E (bungee_elevation)"]
        for nome, val in zip(nomes, cfg):
            print(f"    {nome}: {val:.4f}")

        return self._resultado_otim

    def validar_cruzado(self, k: int = 5) -> dict:
        """
        Validação cruzada K-Fold para avaliar a generalização do modelo.

        Divide os dados em k partes, treina em k-1 e testa na restante,
        repetindo k vezes. Retorna R² e RMSE médios.

        Parâmetros
        ----------
        k : int — número de folds (padrão: 5)

        Retorno
        -------
        dict com métricas por fold e médias.
        """

        if self._X is None:
            raise RuntimeError("Chame carregar_dados() primeiro.")

        print(f"\n=== VALIDAÇÃO CRUZADA {k}-FOLD ===")
        resultado = validacao_cruzada_kfold(self._X, self._y, k=k)

        print(f"\n  R²   médio = {resultado['r2_medio']:.4f} "
              f"(± {resultado['r2_desvio']:.4f})")
        print(f"  RMSE médio = {resultado['rmse_medio']:.2f} cm "
              f"(± {resultado['rmse_desvio']:.2f})")

        return resultado

    # ── Métodos de visualização ───────────────────────────────────────────
    # Cada método de visualização apenas chama a função correspondente
    # em visualization.py, passando os dados já carregados no objeto.

    def plotar_distribuicao(self, salvar: str = None) -> None:
        """Histogramas de todas as variáveis (EDA)."""
        grafico_distribuicao(self.dados, salvar=salvar)

    def plotar_correlacao(self, salvar: str = None) -> None:
        """Mapa de calor de correlações."""
        grafico_correlacao(self.dados, salvar=salvar)

    def plotar_residuos(self, salvar: str = None) -> None:
        """Gráficos de diagnóstico do ajuste."""
        if self._theta is None:
            raise RuntimeError("Chame ajustar_modelo() primeiro.")
        y_pred = prever(self._X, self._theta)
        grafico_residuos(self._y, y_pred, salvar=salvar)

    def plotar_superficie(self, fator_x: int = 0, fator_y: int = 4,
                          salvar: str = None) -> None:
        """
        Corte 2D da superfície do modelo.
        Por padrão, varia A (índice 0) e E (índice 4), que têm maior efeito.
        """
        if self._resultado_otim is None:
            raise RuntimeError("Chame otimizar() primeiro.")

        melhor_key = self._resultado_otim["melhor"]
        ponto_otimo = self._resultado_otim[melhor_key]["configuracao"]

        # Usa o ponto ótimo como valores fixos para os fatores não plotados
        grafico_superficie_2d(
            theta=self.parametros,
            fator_x=fator_x, fator_y=fator_y,
            valores_fixos=ponto_otimo,
            d_alvo=self.target,
            ponto_otimo=ponto_otimo,
            salvar=salvar
        )

    def plotar_comparacao_otimizacao(self, salvar: str = None) -> None:
        """Comparação dos dois métodos de otimização."""
        if self._resultado_otim is None:
            raise RuntimeError("Chame otimizar() primeiro.")
        grafico_comparacao_metodos(
            self._resultado_otim["local"],
            self._resultado_otim["global"],
            self.target, salvar=salvar
        )

    def plotar_validacao_cruzada(self, k: int = 5, salvar: str = None) -> None:
        """Roda a validação cruzada e plota os resultados."""
        resultado = self.validar_cruzado(k=k)
        grafico_validacao_cruzada(resultado, salvar=salvar)

    # ── Métodos especiais ─────────────────────────────────────────────────

    def __repr__(self) -> str:
        """
        Representação técnica: útil no REPL e em logs.
        Aparece quando você digita o nome do objeto no terminal.
        """
        ajustado   = "sim" if self._theta   is not None else "não"
        otimizado  = "sim" if self._resultado_otim is not None else "não"
        return (f"Catapulta(csv='{self.csv_path}', target={self.target}, "
                f"ajustado={ajustado}, otimizado={otimizado})")

    def __str__(self) -> str:
        """
        Representação amigável: aparece quando você usa print(objeto).
        """
        linhas = [
            "=" * 45,
            "  CATAPULTA — Ajuste de Curvas e Otimização",
            "=" * 45,
            f"  Arquivo  : {self.csv_path}",
            f"  Alvo (d*): {self.target} cm",
        ]

        if self._df is not None:
            linhas.append(f"  Dados    : {len(self._df)} observações carregadas")

        if self._metricas is not None:
            linhas.append(f"  R²       : {self._metricas['r2']:.4f}")
            linhas.append(f"  RMSE     : {self._metricas['rmse']:.2f} cm")

        if self._resultado_otim is not None:
            melhor_key = self._resultado_otim["melhor"]
            melhor     = self._resultado_otim[melhor_key]
            linhas.append(f"  Método*  : {melhor['metodo']}")
            linhas.append(f"  Dist. Pr.: {melhor['distancia_prev']} cm")
            linhas.append(f"  Erro     : {melhor['erro_alvo']} cm")

        linhas.append("=" * 45)
        return "\n".join(linhas)
