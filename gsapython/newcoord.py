# -*- coding: utf-8 -*-
# GSA implementation
#
# by Felipe Tajá
# 07 feb 2022

"""
A correction for random visiting.
"""

import numpy as np

from .visita import visita


def newcoord(X_A, lim_min, lim_max, qv, Tqv, icm, NCycles, rng=None,
             escala=None):
    """
    A partir do sorteio conforme a distribuição de Tsallis, gera a nova
    coordenada e corrige para um valor dentro do intervalo
    lim_min-lim_max.

    escala : Se dado, o salto de cada variavel e multiplicado pelo valor
             correspondente (por exemplo lim_max - lim_min). Se None, o
             salto fica em unidades absolutas.
    """
    # Neste contexto, o "icm" é o índice dentro de uma Cadeia de Markov.

    D = len(X_A)
    limites = lim_max - lim_min
    X_t = X_A.copy()
    if NCycles >= D and icm < D:
        # Sorteia 1 variável de cada vez, calculando a função objetivo.
        passo = visita(qv, Tqv, 1, rng)[0]
        if escala is not None:
            passo = passo * escala[icm]
        X_t[icm] = X_A[icm] + passo
    else:
        # Depois das D primeiras variáveis (ou se a cadeia de Markov for
        # menor que D), sorteia todas ao mesmo tempo.
        passo = visita(qv, Tqv, D, rng)
        if escala is not None:
            passo = passo * escala
        X_t = X_A + passo

    # Correção das coordenadas (volta pelo outro lado do intervalo).
    abaixo = X_t < lim_min
    acima = X_t > lim_max
    X_t = np.where(abaixo, lim_min + np.mod(X_t - lim_min, limites), X_t)
    X_t = np.where(acima, lim_max - np.mod(lim_max - X_t, limites), X_t)

    return X_t
