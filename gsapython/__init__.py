# -*- coding: utf-8 -*-
# GSA implementation
#
# by Felipe Tajá
# 07 feb 2022

from ._gsa import gsa, GSAResult

__version__ = "2026.12.07"
__all__ = ["gsa", "GSAResult"]

# Versão 2026.12.07
# Função objetivo pode retornar float do Python; X_0 e limites convertidos
# para float; mostrador de progresso opcional (verbose); histórico
# pré-alocado; correção de limites vetorizada; validação dos parâmetros.
# Resultado retornado como GSAResult (namedtuple, compatível com a tupla),
# com os atributos extras nfev, nrestarts e local_result.
# Gerador de números aleatórios próprio (np.random.default_rng): a mesma
# semente gera resultados diferentes das versões anteriores, e o estado de
# np.random não é mais alterado. seed aceita também um np.random.Generator.
# Novas opções: scale (salto proporcional ao intervalo de cada variável),
# restart_temp_ratio (reinício da temperatura) e local_search /
# local_search_options (busca local final com o SciPy).
# Arquivos movidos para a pasta gsapython/, com pyproject.toml (pip install)
# e testes automatizados em tests/.
#
# Versão 2023.06.30
# Variável __all__
#
# Versão 2022.02.13
# Inclusão de um mostrador de percentagem de progresso.
#
# Versão 2022.02.08
# Eliminação do contador de chamadas da função visita.
# Substituição da matriz de evolução da busca trace_mat por uma lista
# Retirada do tempo de processamento dentro do código da função _gsa
#
# Versão 2022.02.07
# Adequação ao PEP 8 o máximo que meu conhecimento permite.
# Separação das funções em arquivos distintos.
# Agora é possível chamar a função como um módulo independente.
