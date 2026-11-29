"""
Glossário da versão pública: os ramais já chegam mascarados (R01..R27) pelo
script codigo/src/mascarar_publico.py, então não há nomes reais aqui.
"""


def normalizar_ramal(sigla):
    if not sigla or not isinstance(sigla, str):
        return sigla
    return sigla.strip().upper()


def nome_ramal(sigla, formato: str = "completo") -> str:
    s = normalizar_ramal(sigla)
    return s if formato == "sigla" else f"Ramal {s}"
