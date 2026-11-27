# Code for a paper under review

This repository accompanies a paper that is currently under peer review. Results will be added after publication.

## Data
The ADAB database is third-party and is not redistributed here: https://ieee-dataport.org/open-access/adab-database (DOI 10.21227/wpf8-dk19). Extract it as

```
ADAB_extracted/
  set_1/inkml/*.inkml   set_1/upx/*.upx
  set_2/inkml/*.inkml   set_2/upx/*.upx
  set_3/inkml/*.inkml   set_3/upx/*.upx
```

and place `ADAB_extracted` one level above the repository root, or edit `ADAB_ROOT` in `src/config.py`. The train, validation and test indices used are in `data_splits/`.

## How to rerun
1. `pip install -r requirements.txt` (Python 3.13.6 and TensorFlow 2.20.0 on CPU were used, see `configs/environment.json`).
2. Set the vocabulary size with `TOP_K=50` (default) or `TOP_K=100`.
3. Run the notebooks in `notebooks/` in this order: `01_CNN_BiGRU_Aug`, `02_CNN_BiLSTM_Aug`, `03_Hybrid_GRU_Scratch`, `04_Hybrid_GRU_Warmstart`, `05_Hybrid_LSTM_Warmstart`, then `99_Final_Comparison`. Notebooks `04` and `05` load the same-seed models from `01` and `02`.

Seeds are 42, 123 and 2025. Settings are in `src/config.py` and `configs/`. A run takes several hours on a CPU and is restart-safe.
