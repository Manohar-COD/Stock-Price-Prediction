# Stock Price Prediction — Streamlit

A deployable educational stock-price forecasting dashboard using Yahoo Finance data,
Linear Regression, Random Forest, and XGBoost.

## Run locally

1. Install Python 3.10 or 3.11.
2. Open a terminal in this project folder.
3. Create and activate a virtual environment:

   Windows PowerShell:
   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

   macOS/Linux:
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Select **Create app**, choose the repository and branch, and set the main file path to `app.py`.
5. Deploy.

## Example tickers

- Indian NSE: `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`
- US: `AAPL`, `MSFT`, `GOOGL`, `NVDA`

Yahoo Finance data availability and ticker formats can change. If a symbol fails, verify it on Yahoo Finance.

## Methodology and limitations

- Uses adjusted historical closing prices.
- Predicts the next available observation from features known at the current observation.
- Uses a chronological 80/20 split; no random shuffling.
- Reports MAE, RMSE and R² on the later holdout period.
- Multi-step forecasts are recursive and uncertainty compounds.
- Business-day forecast dates do not account for exchange holidays.
- This is an educational demonstration, not financial advice or a reliable trading system.
