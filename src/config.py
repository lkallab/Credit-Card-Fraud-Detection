from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT.parent / 'Credit Card fraurd findings' / 'creditcard.csv'
SHA256 = '76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89'
FEATURES = ['Time', *[f'V{i}' for i in range(1, 29)], 'Amount']
SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
