# FOREX Time Series Forecasting and Comparative Analysis Using Different Deep Learning Approaches

Undergraduate B.Sc. Thesis — Department of Computer Science & Engineering, Port City International University (PCIU)  
**Author:** Naim Uddin | **Supervisor:** Mrs. Manoara Begum

---

## 📌 Overview
Foreign exchange (FOREX) markets exhibit high volatility, noise, and non-stationary price dynamics. This repository contains the preprocessing pipelines, model architectures, and empirical evaluation notebooks for a comparative study of **8 standalone and hybrid deep learning architectures** across **6 major currency pairs** at **5-minute and 15-minute intervals**.

---

## 📊 Dataset & Feature Engineering
- **Source:** Historical 1-minute OHLCV exchange-rate data (`2020-01-01` to `2022-12-23`, sourced from HistData).
- **Currency Pairs Evaluated (6):** `EUR/USD`, `GBP/USD`, `CAD/USD`, `CHF/USD`, `JPY/USD`, `AUD/USD`
- **Timeframes:** Resampled from 1-minute ticks into **5-minute** and **15-minute** intervals.
- **Engineered Features:** `open`, `high`, `low`, `close`, `previous_close`, `hour`, `day`, `week`, `momentum`, `avg_price`, `range`, and `ohlc_price`.
- **Preprocessing:** Missing-value removal, `MinMaxScaler` (`[0, 1]`) normalization, sliding-window sequence generation, and `60/40`, `70/30`, and `80/20` train/validation/test splits.

---

## 🧠 Deep Learning Models Benchmarked
1. **GRU-BiLSTM** (Hybrid Gated Recurrent Unit + Bidirectional LSTM)
2. **GRU-LSTM** (Hybrid Gated Recurrent Unit + Long Short-Term Memory)
3. **CNN-BiLSTM** (1D Convolutional + Bidirectional LSTM)
4. **CNN-LSTM** (1D Convolutional + LSTM)
5. **CNN-GRU** (1D Convolutional + GRU)
6. **BiLSTM** (Standalone Bidirectional LSTM)
7. **LSTM** (Standalone Stacked LSTM)
8. **GRU** (Standalone Gated Recurrent Unit)

- **Training Setup:** Adam optimizer, `ModelCheckpoint`, `LearningRateScheduler`, and `EarlyStopping` (up to 100 epochs).
- **Evaluation Metrics:** Mean Squared Error (`MSE`), Root Mean Squared Error (`RMSE`), Mean Absolute Error (`MAE`), and Coefficient of Determination ($R^2$).

---

## 📈 Key Experimental Highlights
Hybrid recurrent architectures consistently outperformed standalone models across both intraday timeframes:

| Currency Pair | Timeframe | Best Split | Top-Performing Model | MSE | RMSE | MAE | $R^2$ Score |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **EUR/USD** | 5-min | 80-20 | **GRU-LSTM** | 0.00004 | 0.01735 | 0.00356 | **0.99523** |
| **EUR/USD** | 15-min | 70-30 | **GRU-BiLSTM** | 0.00029 | 0.01728 | 0.01556 | **0.99437** |
| **GBP/USD** | 5-min | 60-40 | **CNN-LSTM** | 0.00010 | 0.01000 | 0.00701 | **0.99738** |
| **GBP/USD** | 15-min | 70-30 | **LSTM** | 0.00027 | 0.01453 | 0.01659 | **0.99301** |
| **CAD/USD** | 5-min | 70-30 | **GRU-BiLSTM** | 0.00011 | 0.01090 | 0.00782 | **0.99832** |
| **CAD/USD** | 15-min | 70-30 | **BiLSTM** | 0.00012 | 0.01130 | 0.00816 | **0.99823** |
| **CHF/USD** | 5-min | 60-40 | **CNN-LSTM** | 0.00007 | 0.00861 | 0.00636 | **0.99845** |
| **CHF/USD** | 15-min | 70-30 | **CNN-BiLSTM** | 0.00042 | 0.02063 | 0.01498 | **0.99601** |
| **JPY/USD** | 5-min | 80-20 | **GRU-BiLSTM** | 0.00006 | 0.00788 | 0.00502 | **0.99874** |
| **JPY/USD** | 15-min | 80-20 | **GRU-LSTM** | 0.00004 | 0.00507 | 0.00356 | **0.99845** |
| **AUD/USD** | 5-min | 80-20 | **GRU-LSTM** | 0.00004 | 0.00356 | 0.00356 | **0.99386** |
| **AUD/USD** | 15-min | 80-20 | **BiLSTM** | 0.00027 | 0.01645 | 0.01218 | **0.99564** |

---

## 🛠️ Tech Stack
`Python` • `TensorFlow` • `Keras` • `Scikit-Learn` • `Pandas` • `NumPy` • `Matplotlib` • `Google Colab`

---

## 🚀 How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com
   ```
2. Install dependencies:
   ```bash
   pip install numpy pandas scikit-learn tensorflow matplotlib
   ```
3. Open the currency-pair Jupyter notebooks (e.g., `EUR_USD_15min.ipynb`, `GBP_USD_5min.ipynb`) in Jupyter Notebook or Google Colab and run cells sequentially.

4. Note: Due to embedded training plots, individual notebooks exceed GitHub's inline preview limit—click "View raw" to download or open any notebook directly in Google Colab.


