import argparse
import pickle
import os
import platform
import numpy as np
import pandas as pd
import scipy.stats as sps
from scipy.special import digamma, gammaln
from pathlib import Path

"""
Создаём выборки для составления бенчмарков
"""

def generate_normal_sample(
    mi,
    sample_size,
    dim_count,
    depends_dim_count,
    seed
):
    # создаем benchmark с размером выборок sample_size
    rng = np.random.default_rng(seed=seed)
    # X, Y ~ N((I, Sigma, Sigma^T, I))
    if depends_dim_count > dim_count:
        raise ValueError("Error: depends_dim_count > dim_count")
    if depends_dim_count > 0 and mi == 0:
        raise ValueError("Error: mi == 0, but depends_dim_count > 0")
    if mi != 0 and depends_dim_count == 0:
        raise ValueError("Error: mi != 0, but depends_dim_count == 0")

    sample_benchmark = []

    if mi != 0:
        rho = np.sqrt(-np.expm1(-2 * mi / depends_dim_count))
    else:
        rho = 0
    
    # делаем cov(X, Y) = diag(pho, pho, 0, 0, 0, ...)

    sigma_xy = np.zeros((dim_count, dim_count))
    if depends_dim_count > 0:
        sigma_xy[np.arange(depends_dim_count), np.arange(depends_dim_count)] = rho
    
    cov = np.block([
        [np.eye(dim_count), sigma_xy],
        [sigma_xy.T, np.eye(dim_count)]
    ])
    samples = rng.multivariate_normal(
        mean=np.zeros(dim_count + dim_count),
        cov=cov,
        size=sample_size
    )
    X = samples[:, :dim_count]
    Y = samples[:, dim_count:]
    
    return {
        "X": X,
        "Y": Y,
        "MI": mi,
        "seed": seed,
        "label": "normal"
    }

def generate_uniform_sample(
    mi,
    sample_size,
    dim_count,
    depends_dim_count,
    seed
):
    # создаем benchmark с размером выборок sample_size
    # xi, eta ~ N((I, Sigma, Sigma^T, I))
    # X = F(xi), Y = F(eta) (по компонентно)

    gaussian_dict = generate_normal_sample(mi, sample_size, dim_count, depends_dim_count, seed)
    gaussian_X, gaussian_Y = gaussian_dict["X"], gaussian_dict["Y"]
    # переходим к uniform
    uniform_X = sps.norm(loc=0, scale=1).cdf(gaussian_X)
    uniform_Y = sps.norm(loc=0, scale=1).cdf(gaussian_Y)
    
    return {
        "X": uniform_X,
        "Y": uniform_Y,
        "MI": mi,
        "seed": seed,
        "label": "uniform"
    }

def generate_smooth_uniform_sample(
    eps,
    sample_size,
    dim_count,
    depends_dim_count,
    seed
):
    """Генерирует Smoothed Uniform по модели из main_ru.tex.

    В первых depends_dim_count координатах Y равен X плюс независимый
    равномерный шум на (-eps, eps), в остальных шум прибавляется к
    независимой копии X. Поле MI содержит теоретическую MI в натах.
    Например, при depends_dim_count=4 и eps=0.5 получаем MI=2.
    """
    rng = np.random.default_rng(seed=seed)

    if eps <= 0:
        raise ValueError("Eps should be positive")

    if not (0 <= depends_dim_count and depends_dim_count <= dim_count):
        raise ValueError("Invalid depends_dim_count")

    shape = (sample_size, dim_count)

    X = rng.uniform(0, 1, size=shape)
    new_X = rng.uniform(0, 1, size=shape)
    Z = rng.uniform(-eps, eps, size=shape)

    # Независимые координаты
    Y = new_X + Z

    # Зависимые координаты
    Y[:, :depends_dim_count] = (
        X[:, :depends_dim_count] + Z[:, :depends_dim_count]
    )

    # MI на одну зависимую координату
    mi_per_dim = (
        1 / (4 * eps)
        if eps >= 0.5
        else eps - np.log(2 * eps)
    )

    MI = depends_dim_count * mi_per_dim

    return {
        "X": X,
        "Y": Y,
        "MI": MI,
        "seed": seed,
        "label": "smooth_uniform"
    }

def generate_loggammaexpon_sample(
    theta,
    sample_size,
    dim_count,
    depends_dim_count,
    seed
):
    rng = np.random.default_rng(seed=seed)

    if theta <= 0:
        raise ValueError("Theta must be greater than zero")

    if not (0 <= depends_dim_count and depends_dim_count <= dim_count):
        raise ValueError("Invalid depends_dim_count")

    shape = (sample_size, dim_count)

    exp_X = rng.gamma(
        shape=theta,
        scale=1.0,
        size=shape
    )

    # Вшиваем зависимость
    new_exp_X = rng.gamma(
        shape=theta,
        scale=1.0,
        size=shape
    )

    # Первые depends_dim_count координат зависимы
    new_exp_X[:, :depends_dim_count] = (
        exp_X[:, :depends_dim_count]
    )

    exp_Y = rng.exponential(
        scale=1.0 / new_exp_X,
        size=shape
    )

    X = np.log(exp_X)
    Y = np.log(exp_Y)

    MI = depends_dim_count * (digamma(theta + 1) - np.log(theta))

    return {
        "X": X,
        "Y": Y,
        "MI": MI,
        "seed": seed,
        "label": "loggammaexpon"
    }

def gamma_entropy(alpha, scale=2):
    return (
        alpha
        + np.log(scale)
        + gammaln(alpha)
        + (1 - alpha) * digamma(alpha)
    )

def gamma_mi(alpha, depends_dim_count):
    return depends_dim_count * (
        gamma_entropy(alpha + 0.5)
        - gamma_entropy(alpha)
    )

def generate_quadratic_gamma_sample(
    alpha,
    sample_size,
    dim_count,
    depends_dim_count,
    seed
):
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")

    if not 0 <= depends_dim_count <= dim_count:
        raise ValueError("Invalid depends_dim_count")
    rng = np.random.default_rng(seed=seed)

    X = rng.normal(size=(sample_size, dim_count))
    independent_X = rng.normal(size=(sample_size, dim_count))
    Z = rng.gamma(alpha, 2, size=(sample_size, dim_count))

    # Y = X**2 + Z
    Y = independent_X ** 2 + Z

    # Зависимость только в первых depends_dim_count координатах.
    Y[:, :depends_dim_count] = (
        X[:, :depends_dim_count] ** 2 + Z[:, :depends_dim_count]
    )

    return {
        "X": X,
        "Y": Y,
        "MI": gamma_mi(alpha, depends_dim_count),
        "seed": seed,
        "label": "quadratic_gamma"
    }