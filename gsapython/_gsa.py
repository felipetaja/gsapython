# -*- coding: utf-8 -*-
# GSA implementation
# by Felipe Tajá
# 13 feb 2022

"""
A Generalized Simulated Annealing global algorithm.
"""

from collections import namedtuple

import numpy as np

from .temperature import temperature
from .newcoord import newcoord
from .acceptance import acceptance


class GSAResult(namedtuple(
        "GSAResult", ["X_min", "f_min", "trace", "counts", "f_accepted"])):
    """Resultado do gsa.

    Pode ser usado como tupla de 5 itens (X_min, f_min, trace, counts,
    f_accepted) ou pelos nomes (res.X_min, ...). Tem tambem os atributos
    extras (fora da tupla):

    nfev         : numero total de avaliacoes da funcao objetivo;
    nrestarts    : numero de reinicios (ver restart_temp_ratio);
    local_result : resultado do scipy.optimize.minimize, ou None se
                   local_search=False.
    """
    # Sem __slots__, para permitir os atributos extras acima.


def _checa_parametros(lim_min, lim_max, X_0, qv, T0, NCycles, NStopMax,
                      restart_temp_ratio, local_search_options):
    """Verifica os parametros de entrada e levanta ValueError se houver erro."""
    if lim_min.ndim != 1 or lim_min.shape != lim_max.shape:
        raise ValueError("lim_min e lim_max devem ser vetores de mesmo tamanho.")
    if lim_min.size == 0:
        raise ValueError("lim_min e lim_max nao podem ser vazios.")
    if not (np.all(np.isfinite(lim_min)) and np.all(np.isfinite(lim_max))):
        raise ValueError("lim_min e lim_max devem ser finitos.")
    if np.any(lim_min >= lim_max):
        raise ValueError("Cada lim_min deve ser menor que o lim_max correspondente.")
    if X_0 is not None:
        if X_0.shape != lim_min.shape:
            raise ValueError("X_0 deve ter o mesmo tamanho de lim_min e lim_max.")
        if np.any(X_0 < lim_min) or np.any(X_0 > lim_max):
            raise ValueError("X_0 deve estar dentro do intervalo lim_min-lim_max.")
    if not 1.0 < qv < 3.0:
        raise ValueError("qv deve estar no intervalo (1, 3).")
    if not T0 > 0.0:
        raise ValueError("T0 deve ser maior que zero.")
    if int(NCycles) != NCycles or NCycles < 1:
        raise ValueError("NCycles deve ser um inteiro maior ou igual a 1.")
    if int(NStopMax) != NStopMax or NStopMax < 1:
        raise ValueError("NStopMax deve ser um inteiro maior ou igual a 1.")
    if restart_temp_ratio is not None and not 0.0 < restart_temp_ratio < 1.0:
        raise ValueError("restart_temp_ratio deve ser None ou estar em (0, 1).")
    if local_search_options is not None and not isinstance(local_search_options, dict):
        raise ValueError("local_search_options deve ser None ou um dict.")


def gsa(func, lim_min, lim_max,
        X_0=None, qv=2.0, qa=1.0, T0=100.0,
        NCycles=1, NStopMax=10000,
        cvg=None, seed=None, verbose=False, scale=False,
        restart_temp_ratio=None, local_search=False,
        local_search_options=None):
    """
    Minimizacao de funcao de varias variaveis via Generalized
    Simulated Annealing.

    Usa-se como dados de ENTRADA os seguintes parametros:

    func     : Funcao objetivo. Deve retornar um numero (float ou escalar
               do NumPy);
    lim_min  : Limite minimo das variaveis de busca;
    lim_max  : Limite maximo das variaveis de busca;
    X_0      : Coordenada inicial. Caso nao incluido, X_0 e sorteado
               aleatoriamente entre lim_min e lim_max;
    qv       : Parametro controlador função distribuição (visita), em
               (1, 3) - Padrao 2.0 (Distribuição de Cauchy-Lorentz);
    qa       : Parametro controlador da funcao aceitacao (acceptance) -
               Padrao 1.0 (Critério de Boltzmann);
    T0       : Temperatura inicial - Padrão 100.0, mas recomenda-se que
               seja maior ou igual ao dobro do maximo valor da funcao a
               ser otimizada dentro do dominio;
    NCycles  : Quantidade de ciclos a temperatura constante (tamanho da
               cadeia de Markov) - Padrao 1, mas recomenda-se que seja o
               dobro da quantidade de variáveis;
    NStopMax : Quantidade de ciclos com temperatura decrescente ou número
               de cadeias de Markov - Padrao 10000;
    cvg      : Valor no qual considera-se a convergência - Padrão None;
    seed     : Semente do gerador de numeros aleatorios (int) ou um
               np.random.Generator - Padrão None. O gsa usa um gerador
               proprio e nao altera o estado de np.random;
    verbose  : Se True, mostra a percentagem concluida (a cada 1 %) e o
               aviso de convergencia - Padrão False;
    scale    : Se True, o salto de cada variavel e proporcional a largura
               do seu intervalo (lim_max - lim_min), como se todas as
               variaveis fossem normalizadas para [0, 1]. Util quando as
               variaveis tem escalas muito diferentes. Se False, o salto
               e em unidades absolutas - Padrão False;
    restart_temp_ratio : Se dado, quando a temperatura cai abaixo de
               T0 * restart_temp_ratio, a temperatura volta a T0 e a busca
               recomeca a partir do melhor ponto encontrado. Vale (0, 1),
               por exemplo 2e-5. Atencao: T/T0 diminui devagar para qv
               pequeno (com qv = 2, T/T0 = 1/passo), entao o reinicio so
               ocorre se NStopMax for grande o bastante - Padrão None (sem
               reinicio);
    local_search : Se True, ao final aplica uma busca local
               (scipy.optimize.minimize, metodo L-BFGS-B, respeitando os
               limites) a partir do melhor ponto. O resultado so e usado
               se for melhor. Precisa do SciPy - Padrão False;
    local_search_options : dict com argumentos extras para o
               scipy.optimize.minimize (por exemplo {"method": "Powell"}
               ou {"options": {"maxiter": 200}}) - Padrão None.

    Como SAIDA, obtem-se um GSAResult (namedtuple), que pode ser
    desempacotado como tupla ou acessado pelos nomes. Em ordem,

    [0] X_min    : Coordenadas do minimo encontrado;
    [1] f_min    : Valor minimo encontrado da funcao objetivo;
    [2] trace    : Lista contendo a progressão da busca. Sao 4 arrays
                   com (passos + 1) elementos cada (o primeiro e o ponto
                   inicial). Cada array representa, em ordem,
                   [0] numero do passo;
                   [1] temperatura;
                   [2] valor da funcao;
                   [3] valor do minimo da funcao;
    [3] counts   : Lista com:
                   [0] numero de pontos de descida;
                   [1] numero de pontos aceitos de subida;
                   [2] numero de pontos rejeitados;
                   Lembrando-se que o numero total de passos e igual a
                   ndescida + nsubidaA + nsubidaR;
    [4] f_accepted: Array com o valor da funcao no ultimo ponto aceito, a
                   cada passo.
    """
    # Conversões
    lim_min = np.asarray(lim_min, dtype=float)
    lim_max = np.asarray(lim_max, dtype=float)
    if X_0 is not None:
        X_0 = np.asarray(X_0, dtype=float)

    # Avisos para parametros errados
    _checa_parametros(lim_min, lim_max, X_0, qv, T0, NCycles, NStopMax,
                      restart_temp_ratio, local_search_options)
    NCycles = int(NCycles)
    NStopMax = int(NStopMax)

    if local_search:
        try:
            from scipy.optimize import minimize
        except ImportError as erro:
            raise ImportError("local_search=True precisa do SciPy "
                              "(pip install scipy).") from erro

    # Conta as avaliações da função objetivo.
    nfev = 0

    def fobj(x):
        nonlocal nfev
        nfev += 1
        return float(func(x))

    # Gerador de números aleatórios próprio (não altera o np.random global)
    rng = np.random.default_rng(seed)

    # Dimensão da busca
    D = len(lim_min)

    # Sorteia o ponto inicial -> X_0
    # Sorteio conforme distribuiçao uniforme entre lim_min e lim_max.
    if X_0 is None:
        X_0 = (lim_max - lim_min) * rng.random(D) + lim_min

    # Convenção utilizada para as coordenadas (X) e a função objetivo (func).
    # _0    - Ponto inicial
    # _Min  - Mínimo encontrado
    # _t    - Ponto corrente (tempo t)
    # _A    - Ponto aceito anterior (tempo t-1).
    #
    # Escala do salto de cada variável (None = unidades absolutas).
    escala = (lim_max - lim_min) if scale else None

    X_Min = X_0.copy()
    X_A = X_0.copy()

    func_0 = fobj(X_0)
    func_Min = func_0
    func_A = func_0

    # Contadores
    ndescida = 0  # Aceitos por movimentos de descida
    nsubidaA = 0  # Aceitos por movimentos de subida
    nsubidaR = 0  # Rejeitados por movimentos de subida
    nsn = 0       # Numeros de calculos realizados (step number)
    nrestarts = 0  # Reinicios da temperatura
    k = 0          # Tempo da temperatura (volta a 1 a cada reinicio)

    # Vetores do histórico, alocados com o tamanho máximo possível.
    ntot = NStopMax * NCycles + 1
    tp = np.empty(ntot)         # Temperatura
    lcofv = np.empty(ntot)      # Funcao objetivo em todos os pontos
    lcMofv = np.empty(ntot)     # Minimo atual
    func_plot = np.empty(ntot)  # Funcao somente nas coordenadas aceitas
    tp[0] = T0
    lcofv[0] = func_0
    lcMofv[0] = func_0
    func_plot[0] = func_0

    ultimo_pct = -1
    # Loop principal do GSA.
    for i in range(1, NStopMax + 1):  # Reduz a temperatura conforme qv.
        k += 1
        T = temperature(T0, qv, k)    # Calcula a temperatura corrente
        if restart_temp_ratio is not None and T < T0 * restart_temp_ratio:
            # Reinicio: volta à temperatura inicial a partir do melhor ponto.
            nrestarts += 1
            k = 1
            T = T0
            X_A = X_Min.copy()
            func_A = func_Min
        if verbose:
            pct = (100 * i) // NStopMax
            if pct != ultimo_pct:
                ultimo_pct = pct
                print('Concluindo: {:3d} %'.format(pct), flush=True)

        # Loop com temperatura constante.
        for j in range(NCycles):
            nsn += 1
            tp[nsn] = T

            # Sorteio das novas coordenadas
            X_t = newcoord(X_A, lim_min, lim_max, qv, T, j, NCycles, rng,
                           escala)

            # Calcula a função objetivo para a nova variável
            func_t = fobj(X_t)
            lcofv[nsn] = func_t

            # Critério de aceitação
            if func_t <= func_A:  # Movimento de descida (aceito)
                ndescida += 1

                # _A sao os movimentos aceitos
                X_A = X_t.copy()
                func_A = func_t

                # Atualiza o minimo encontrado
                if func_t <= func_Min:
                    X_Min = X_t.copy()
                    func_Min = func_t
            else:
                # Movimento de subida (conforme o critério de aceitação)
                a = rng.random()
                b = acceptance(E_t=func_t, E_0=func_A, T=T / k, qa=qa)
                if a < b:
                    nsubidaA += 1
                    X_A = X_t.copy()
                    func_A = func_t
                else:
                    nsubidaR += 1
            func_plot[nsn] = func_A
            lcMofv[nsn] = func_Min

        # Se a função for menor que este limite, considera-se convergido.
        if cvg is not None and func_Min < cvg:
            if verbose:
                print('*** CONVERGENCE ***', flush=True)
            break

    # Busca local final a partir do melhor ponto.
    local_result = None
    if local_search:
        opcoes = dict(method="L-BFGS-B", bounds=list(zip(lim_min, lim_max)))
        opcoes.update(local_search_options or {})
        local_result = minimize(fobj, X_Min, **opcoes)
        X_loc = np.clip(local_result.x, lim_min, lim_max)
        func_loc = fobj(X_loc)
        if func_loc < func_Min:
            X_Min = X_loc
            func_Min = func_loc

    # Descarta as posições não usadas (caso de convergência antecipada).
    m = nsn + 1
    trace_mat = [np.arange(m), tp[:m], lcofv[:m], lcMofv[:m]]
    n = [ndescida, nsubidaA, nsubidaR]

    res = GSAResult(X_Min, func_Min, trace_mat, n, func_plot[:m])
    res.nfev = nfev
    res.nrestarts = nrestarts
    res.local_result = local_result
    return res
