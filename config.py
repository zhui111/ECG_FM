import os

ROOT = os.environ.get('ECGFM_ROOT', os.path.dirname(os.path.abspath(__file__)))
RAW = f'{ROOT}/data/ptb-xl'
PROC = f'{ROOT}/data/processed'
EMB = f'{ROOT}/emb'
RUNS = f'{ROOT}/runs'
PRETRAINED = f'{ROOT}/pretrained'

os.environ.setdefault('MODELSCOPE_CACHE', PRETRAINED)
os.environ.setdefault('HF_HOME', f'{ROOT}/hf_home')

SUPER = ['NORM', 'MI', 'STTC', 'CD', 'HYP']
TRAIN_FOLDS, VAL_FOLD, TEST_FOLD = list(range(1, 9)), 9, 10
