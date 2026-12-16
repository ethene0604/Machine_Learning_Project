import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .data import FEATURES


def preprocess():
    amounts = Pipeline([("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler())])
    return ColumnTransformer([("amounts", amounts, FEATURES)], remainder="drop")


def projection():
    return PCA(n_components=2, svd_solver="full")
