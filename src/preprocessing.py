import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from .config import FEATURES


def build_preprocessor():
    # Keep original PCA features unchanged, as in historical methodology.
    # All learned transformations must be fitted within the training fold.
    return ColumnTransformer([
        ('time', StandardScaler(), ['Time']),
        ('amount', Pipeline([
            ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
            ('scale', StandardScaler()),
        ]), ['Amount']),
        ('pca', 'passthrough', [f'V{i}' for i in range(1, 29)]),
    ], verbose_feature_names_out=False)
