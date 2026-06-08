# data_loader.py
# Responsabilidade: ler o CSV, validar as colunas e retornar um DataFrame limpo.
# Separar isso num módulo próprio é boa prática: se o formato do CSV mudar,
# você só precisa alterar este arquivo.

import pandas as pd


# Colunas que esperamos encontrar no CSV (conforme enunciado)
COLUNAS_ESPERADAS = [
    "ensaio",
    "replica",
    "release_angle",
    "firing_angle",
    "cup_elevation",
    "pin_elevation",
    "bungee_elevation",
    "distancia",
]

# Limites de cada fator (conforme Tabela 1 do enunciado)
LIMITES = {
    "release_angle":    (156, 176),
    "firing_angle":     (90,  140),
    "cup_elevation":    (211, 290),
    "pin_elevation":    (100, 200),
    "bungee_elevation": (100, 200),
}


def carregar_csv(caminho: str) -> pd.DataFrame:
    """
    Lê o arquivo CSV e faz validações básicas.

    Parâmetros
    ----------
    caminho : str
        Caminho para o arquivo .csv (ex: "data/catapulta_doe.csv")

    Retorno
    -------
    pd.DataFrame
        DataFrame com os dados validados e prontos para uso.

    Erros levantados
    ----------------
    FileNotFoundError  : se o arquivo não existir no caminho informado.
    ValueError         : se alguma coluna esperada estiver ausente.
    """

    # 1. Tentar abrir o arquivo — se não existir, levanta FileNotFoundError
    try:
        df = pd.read_csv(caminho)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Arquivo não encontrado: '{caminho}'. "
            "Verifique se o caminho está correto."
        )

    # 2. Verificar se todas as colunas esperadas estão presentes
    colunas_faltando = [c for c in COLUNAS_ESPERADAS if c not in df.columns]
    if colunas_faltando:
        raise ValueError(
            f"Colunas ausentes no CSV: {colunas_faltando}. "
            f"Colunas encontradas: {list(df.columns)}"
        )

    # 3. Verificar se há linhas com valores ausentes (NaN)
    n_nulos = df.isnull().sum().sum()
    if n_nulos > 0:
        print(f"[Aviso] Encontradas {n_nulos} célula(s) com valor ausente. "
              "Essas linhas serão removidas.")
        df = df.dropna()

    # 4. Remover linhas duplicadas, se houver
    n_antes = len(df)
    df = df.drop_duplicates()
    n_depois = len(df)
    if n_depois < n_antes:
        print(f"[Aviso] Removidas {n_antes - n_depois} linha(s) duplicada(s).")

    # 5. Resetar o índice após possíveis remoções
    df = df.reset_index(drop=True)

    print(f"[OK] CSV carregado: {len(df)} observações, {len(df.columns)} colunas.")
    return df


def resumo_exploratório(df: pd.DataFrame) -> dict:
    """
    Calcula estatísticas descritivas básicas do DataFrame.

    Parâmetros
    ----------
    df : pd.DataFrame
        DataFrame retornado por carregar_csv().

    Retorno
    -------
    dict com:
        - "shape"     : (n_linhas, n_colunas)
        - "describe"  : tabela de estatísticas (pd.DataFrame)
        - "correlacao": matriz de correlação entre os fatores e a distância
    """

    # Colunas numéricas de interesse (excluímos ensaio e replica, que são IDs)
    colunas_analise = [
        "release_angle", "firing_angle", "cup_elevation",
        "pin_elevation", "bungee_elevation", "distancia"
    ]

    resultado = {
        "shape": df.shape,
        # describe() retorna: count, mean, std, min, 25%, 50%, 75%, max
        "describe": df[colunas_analise].describe().round(2),
        # corr() calcula o coeficiente de Pearson entre cada par de variáveis
        "correlacao": df[colunas_analise].corr().round(3),
    }

    return resultado
