# Why Social Bot Detectors Do Not Transfer Between Benchmarks

Code for the study of cross-dataset transfer between TwiBot-20 and TwiBot-22.

## Data
The datasets are not included. Request them from their authors and place the
processed folds in `data/twibot20/processed/folds` and
`data/twibot22/processed/folds`.

## Installation
pip install -r requirements.txt

## Execution order
1. Preprocessing: `notebooks/02_preprocessing_twibot20.ipynb`
   and `src/02_preprocessing_twitbot22.py`
2. Baselines and SHAP: `03`, `04`, `05`, `09`
3. Drift and transfer: `10`, `06`, `15b`
4. Stable subset: `07`, `11b`, `13b`, `14`, `14a`–`14e`, `16b`
5. Calibration, ablation and domain adaptation: `12`, `17`, `18`
6. Exececute: `19`
