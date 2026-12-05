from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline
from .config import SEED

SAMPLERS = ('unsampled', 'undersampled', 'hybrid')


def build_sampler(name, seed=SEED):
    if name == 'unsampled':
        return 'passthrough'
    if name == 'undersampled':
        return RandomUnderSampler(sampling_strategy=1.0, random_state=seed)
    if name == 'hybrid':
        return Pipeline([
            ('smote', SMOTE(sampling_strategy=0.2, random_state=seed)),
            ('under', RandomUnderSampler(sampling_strategy=0.5, random_state=seed)),
        ])
    raise ValueError(f'Unknown sampler: {name}')
