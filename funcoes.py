#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Funções a serem otimizadas

@author: felipe
"""
import numpy as np

def poli(x):
    # Polinomio grau 4
    # Para 4 dimensões, mínimo em x = -2.9 com y(x) = 0
    # -5 a 5
    return np.sum((np.array(x)**2 - 8)**2) + 5 * np.sum(x) + 57.3276
def rastrigin(x):
    # Para 2D, f(0,0) = 0
    # -5.12 a +5.12
    A = 10
    return A*len(x) + np.sum(x * x - A * np.cos(2 * np.pi * x))
def auckley(x):
    # 2D f(0, 0) = 0
    # -5 a +5
    a1 = -0.2 * np.sqrt(0.5 * (x[0]**2 + x[1]**2))
    a2 = 0.5 * (np.cos(2*np.pi*x[0]) + np.cos(2*np.pi*x[1]))
    return -20 * np.exp(a1) - np.exp(a2) + np.exp(1) + 20
def sphere(x):
    # nD - f(0, ..., 0) = 0
    # -inf a +inf
    return np.sum(x**2)
def rosenbrock(x):
    # nD - f(1, ..., 1) = 0
    # -inf a +inf
    a = (x[1] - x[0]**2)**2
    b = (1 - x)**2
    return 100 * a + np.sum(b)
def beale(x):
    # 2D f(3, 0.5) = 0
    # -4.5 a 4.5
    a = (1.500 - x[0] + x[0] * x[1])**2
    b = (2.250 - x[0] + x[0] * x[1]**2)**2
    c = (2.625 - x[0] + x[0] * x[1]**3)**2
    return a + b + c
# ****************************************************************************
def gp(x):
    # 2D f(0, -1) = 3
    # -2 a 2
    a = x[0] + x[1] + 1
    b = 19 - 14 * x[0] + 3 * x[0]**2 - 14 * x[1] + 6 * x[0] * x[1] + 3 * x[1]**2
    c = 2 * x[0] - 3 * x[1]
    d = 18 - 32 * x[0] + 12 * x[0]**2 + 48 * x[1] - 36 * x[0] * x[1] + 27 * x[1]**2
    return (1 + a**2 * b) * (30 + c**2 * d)
def booth(x):
    # 2D f(1, 3) = 0
    # -10 a 10
    a = x[0] + 2 * x[1] - 7
    b = 2 * x[0] + x[1] - 5
    return a**2 + b**2
def bukin6(x):
    # 2D f(-10, 1) = 0
    # -15 < x < -5
    # -3 < y < 3
    a = np.abs(x[1] - 0.01 * x[0]**2)
    b = 0.01 * np.abs(x[0] + 10)
    return 100 * np.sqrt(a) + b
def matyas(x):
    # 2D f(0, 0) = 0
    # -10 a 10
    return 0.26 * (x[0]**2 + x[1]**1) - 0.48 * x[0] * x[1]
def levi13(x):
    # 2D f(1, 1) = 0
    # -10 a 10
    a = np.sin(3 * np.pi * x[0])
    b = x[0] - 1
    c = np.sin(3 * np.pi * x[1])
    d = (x[1] - 1)
    e = np.sin(2 * np.pi * x[1])
    return a**2 + b**2 * (1 + c**2) + d**2 * (1 + e**2)
def himmelblau(x):
    # 2D degenerado
    # f(3, 2)
    # f(-2.8, 3.1)
    # f(-3.8, -3.3)
    # f(3.6, -1.8) = 0
    # -5 a 5
    a = x[0] * x[0] + x[1] - 11
    b = x[0] + x[1] * x[1] - 7
    return a * a + b * b
def thc(x):
    # 2D f(0, 0) = 0
    # -5 a 5
    return 2 * x[0]**2 - 1.05 * x[0]**4 + 1/6 * x[0]**6 + x[0] * x[1] + x[1]**2
def easom(x):
    # 2D f(pi, pi) = -1
    # -100 a 100
    a = np.cos(x[0])
    b = np.cos(x[1])
    c = x[0] - np.pi
    d = x[1] - np.pi
    return -a * b * np.exp(-(c**2 + d**2))
def cit(x):
    #2D degenerado
    # f(1.3, -1.3)
    # f(1.3, 1.3)
    # f(-1.3, 1.3)
    # f(-1.3, -1.3) = -2.06
    # -10 a 10
    a = np.sin(x[0])
    b = np.sin(x[1])
    c = np.sqrt(x[0]**2 + x[1]**2) / np.pi
    d = 100 - c
    e = np.exp(np.abs(d))
    f = np.abs(a * b * e)
    return -0.0001 * np.power(f + 1, 0.1)
def eggholder(x):
    # 2D f(512, 404.2) = -959.6
    # -550 a 550
    a = x[1] + 47
    b = np.abs(x[0]/2 + a)
    c = np.abs(x[0] - a)
    return -a * np.sin(np.sqrt(b)) - x[0] * np.sin(np.sqrt(c))
def holdertable(x):
    # 2D degenerado
    # f(8.06, 9.66)
    # f(-8.06, 9.66)
    # f(8.06, -9.66)
    # f(-8.06, -9.66) = -19.21
    # -10 a 10
    a = np.sin(x[0])
    b = np.cos(x[1])
    c = np.sqrt(x[0]**2 + x[1]**2) / np.pi
    e = np.exp(np.abs(1 - c))
    return -np.abs(a * b * e)
# ****************************************************************************
def mccormick(x):
    # 2D f(-0.5, -1.5) = -1.9
    # -1.5 < x < 4
    # -3 < y < 4
    a = np.sin(x[0] + x[1])
    b = x[0] - x[1]
    return a + b**2 - 1.5 * x[0] + 2.5 * x[1] + 1
def schaffer2(x):
    # 2D f(0, 0) = 0
    # -100 a 100
    a = x[0]**2 - x[1]**2
    b = np.sin(a)
    c = x[0]**2 + x[1]**2
    return 0.5 + (b**2 - 0.5)/(1 + 0.001 * c)**2
def schaffer4(x):
    # 2D degenerado
    # f(0, 1.25)
    # f(0, -1.25) = 0.29
    # -100 a 100
    a = np.abs(x[0]**2 - x[1]**2)
    b = np.sin(a)
    d = np.cos(b)
    c = x[0]**2 + x[1]**2
    return 0.5 + (d**2 - 0.5)/(1 + 0.001 * c)**2
