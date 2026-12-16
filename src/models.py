from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

from .data import CFG
from .preprocess import preprocess, projection


def kmeans(k=3, *, pca=False, seed=CFG["seed"], n_init=None):
    params = dict(CFG["kmeans"])
    if n_init is not None:
        params["n_init"] = n_init
    steps = [("pre", preprocess())]
    if pca:
        steps.append(("pca", projection()))
    model = KMeans(n_clusters=k, random_state=seed, **params)
    return Pipeline(steps + [("model", model)])


def gmm3():
    """Reference configuration for integrating the three-model report."""
    model = GaussianMixture(random_state=CFG["seed"], **CFG["gmm3"])
    return Pipeline([("pre", preprocess()), ("model", model)])
