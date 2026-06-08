# __init__.py
# Este arquivo transforma a pasta "catapulta/" em um pacote Python.
# Quando alguém escreve "from catapulta import Catapulta", Python
# procura aqui para saber o que está disponível no pacote.

from .model import Catapulta  # exporta a classe principal diretamente

__version__ = "1.0.0"
__all__ = ["Catapulta"]
