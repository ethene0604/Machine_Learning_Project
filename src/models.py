"""B owns Dummy/LR. C supplies fitted SVM/RF pipelines through the handoff contract."""
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from .preprocess import make_preprocessor
from .config import SEED


def make_pipeline(clf, scale=True, features=None):
    return Pipeline([('preprocess', make_preprocessor(scale, features)), ('clf', clf)])


def make_model(model_id, features=None):
    if model_id == 'dummy':
        return make_pipeline(DummyClassifier(strategy='most_frequent'), scale=False, features=features)
    if model_id == 'lr':
        # lbfgs uses multinomial loss for 7 classes in the frozen scikit-learn version.
        return make_pipeline(LogisticRegression(C=1., solver='lbfgs', max_iter=2000,
                                                class_weight=None, random_state=SEED), features=features)
    raise ValueError(f'{model_id}: C must provide this model; B does not train it.')
