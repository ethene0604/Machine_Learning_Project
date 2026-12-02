from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from .config import FEATURES


def make_preprocessor(scale=True, features=None):
    """Return an UNFITTED transformer; drop row_id, Class and any extra columns."""
    return ColumnTransformer(
        [('numeric', StandardScaler() if scale else 'passthrough', list(FEATURES if features is None else features))],
        remainder='drop', verbose_feature_names_out=False,
    )
