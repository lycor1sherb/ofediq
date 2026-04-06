# FedOGD (TPAMI 2023 OFL baseline) – runnable skeleton

This project reproduces the FedOGD baseline protocol described in:
D. Kwon et al., "Tighter Regret Analysis and Optimization of Online Federated Learning", TPAMI 2023.

## 1) Setup
pip install -r requirements.txt

## 2) Quick run (small K/T for sanity)
python run_fedogd.py --dataset mnist --K 100 --T 200 --eta 0.01 --device cuda

## 3) Paper-like scale (may be slow)
python run_fedogd.py --dataset mnist --K 1000 --T 2000 --eta 0.01 --device cuda

## 4) Datasets
Vision datasets are auto-downloaded by torchvision.

For tabular datasets:
- air_quality: will attempt to download from UCI and preprocess (regression, y normalized to [0,1])
- appliances: will attempt to download from UCI and preprocess (regression, y normalized to [0,1])
- room_occupancy: please place your CSV at data/raw/room_occupancy.csv
  and set column names via CLI flags.

Example:
python run_fedogd.py --dataset room_occupancy \
  --room_csv data/raw/room_occupancy.csv \
  --room_label_col Occupancy \
  --room_feature_cols Temperature Humidity Light CO2 HumidityRatio ... \
  --K 200 --T 300 --eta 0.01
