from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from .config import SEED

MODELS = ('majority', 'logistic', 'xgboost', 'svm', 'knn')


def build_model(name, seed=SEED):
    if name == 'majority':
        return DummyClassifier(strategy='most_frequent')
    if name == 'logistic':
        return LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    if name == 'xgboost':
        return XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
            subsample=1.0, colsample_bytree=1.0, scale_pos_weight=1.0,
            eval_metric='logloss', tree_method='hist', random_state=seed, n_jobs=2)
    if name == 'svm':
        return LinearSVC(C=1.0, dual=False, max_iter=10000, random_state=seed)
    if name == 'knn':
        return KNeighborsClassifier(n_neighbors=7, metric='manhattan', n_jobs=2)
    raise ValueError(f'Unknown model: {name}')
