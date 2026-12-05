from src.data import load_data, split_data, development_cv
from src.preprocessing import build_preprocessor
from src.evaluation import evaluate
import numpy as np


def main():
    df = load_data()
    X_dev, X_test, y_dev, y_test = split_data(df)
    assert set(X_dev.index).isdisjoint(X_test.index)
    print('Verified cleaned rows:', len(df))
    print('Development rows:', len(X_dev), 'fraud:', int(y_dev.sum()))
    print('Reserved test rows:', len(X_test))
    for i, (train, val) in enumerate(development_cv().split(X_dev,y_dev),1):
        pre = build_preprocessor()
        a = pre.fit_transform(X_dev.iloc[train])
        b = pre.transform(X_dev.iloc[val])
        assert a.shape[1] == b.shape[1] == 30
        baseline = evaluate(y_dev.iloc[val], np.zeros(len(val)))
        print(f'Fold {i}: train={len(train)}, validation={len(val)}, fraud={int(y_dev.iloc[val].sum())}, baseline AP={baseline["average_precision"]:.6f}')
    print('Foundation checks passed. No test-set predictions or model fitting performed.')

if __name__ == '__main__':
    main()
