from numba_stats import norm


def cdf(x):
    return norm.cdf(x, 0, 1)


def pdf(x):
    return norm.pdf(x, 0, 1)

