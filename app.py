import warnings
warnings.filterwarnings("ignore")

from datetime import date
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import clone

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


# ---------------------------- Page configuration ----------------------------
st.set_page_config(
    page_title="Stock Price Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📈 Stock Price Prediction")
st.caption(
    "Explore historical market data, compare machine-learning models, "
    "and generate experimental forecasts. This is an educational tool, not financial advice."
)

FEATURE_COLUMNS = [
    "close_now", "lag_1", "lag_2", "lag_3", "lag_5",
    "ma_5", "ma_10", "ma_20", "return_1", "volatility_5"
]


# ---------------------------- Data functions ---------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def load_stock_data(ticker: str, period: str) -> pd.DataFrame:
    """Download adjusted historical OHLCV data from Yahoo Finance."""
    stock = yf.Ticker(ticker)
    data = stock.history(period=period, interval="1d", auto_adjust=True)

    if data is None or data.empty:
        raise ValueError(
            "No data was returned. Check the ticker symbol or try another period."
        )

    # Keep the app robust if the provider returns multi-level columns.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = ["Close", "Volume"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Downloaded data is missing required columns: {missing}")

    data = data.copy()
    data.index = pd.to_datetime(data.index)
    if getattr(data.index, "tz", None) is not None:
        data.index = data.index.tz_localize(None)

    for column in ["Open", "High", "Low", "Close", "Volume"]:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=["Close"])
    data = data[data["Close"] > 0]
    if len(data) < 80:
        raise ValueError(
            "Not enough historical observations to train reliably. "
            "Choose a longer period or another ticker."
        )
    return data


def make_feature_frame(close: pd.Series) -> pd.DataFrame:
    """Build features using information available on each date."""
    frame = pd.DataFrame(index=close.index)
    frame["close_now"] = close
    frame["lag_1"] = close.shift(1)
    frame["lag_2"] = close.shift(2)
    frame["lag_3"] = close.shift(3)
    frame["lag_5"] = close.shift(5)
    frame["ma_5"] = close.rolling(5).mean()
    frame["ma_10"] = close.rolling(10).mean()
    frame["ma_20"] = close.rolling(20).mean()
    frame["return_1"] = close.pct_change()
    frame["volatility_5"] = close.pct_change().rolling(5).std()
    return frame


def create_supervised_data(data: pd.DataFrame):
    close = data["Close"].astype(float)
    features = make_feature_frame(close)
    # At date t, predict the close at the next available trading session.
    target = close.shift(-1).rename("next_close")
    combined = features.join(target).replace([np.inf, -np.inf], np.nan).dropna()
    return combined[FEATURE_COLUMNS], combined["next_close"]


def build_models():
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=350,
            max_depth=10,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }
    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(
            n_estimators=350,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=2,
        )
    return models


def calculate_metrics(actual, predicted):
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": rmse,
        "R²": float(r2_score(actual, predicted)),
    }


def forecast_future(model, historical_close: pd.Series, days: int):
    """Recursive multi-step forecast; each predicted close feeds the next step."""
    working = historical_close.astype(float).copy()
    results = []

    for _ in range(days):
        features = make_feature_frame(working).iloc[[-1]][FEATURE_COLUMNS]
        if features.isna().any(axis=None):
            raise ValueError("Not enough recent data to create forecasting features.")

        prediction = float(model.predict(features)[0])
        # A price cannot be negative; clipping is a numerical safeguard, not a market rule.
        prediction = max(prediction, 0.0)

        next_date = working.index[-1] + pd.offsets.BDay(1)
        results.append({"Forecast Date": next_date, "Predicted Close": prediction})
        working.loc[next_date] = prediction

    return pd.DataFrame(results)


def make_line_chart(data: pd.DataFrame, x, y, title, name, color=None):
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x, y=y, mode="lines", name=name,
            line=dict(width=2, color=color),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price",
        hovermode="x unified",
        template="plotly_white",
        height=430,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


# ---------------------------- Sidebar ----------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    ticker = st.text_input(
        "Stock ticker",
        value="RELIANCE.NS",
        help="Examples: RELIANCE.NS, TCS.NS, INFY.NS, AAPL, MSFT, GOOGL",
    ).strip().upper()

    period_label = st.selectbox(
        "Historical period",
        ["1 year", "2 years", "5 years", "10 years", "Maximum"],
        index=2,
    )
    period_map = {
        "1 year": "1y",
        "2 years": "2y",
        "5 years": "5y",
        "10 years": "10y",
        "Maximum": "max",
    }
    period = period_map[period_label]

    forecast_days = st.slider(
        "Forecast horizon (business days)",
        min_value=1,
        max_value=10,
        value=5,
    )
    st.caption("Data source: Yahoo Finance via yfinance.")
    refresh = st.button("🔄 Refresh data", use_container_width=True)


if not ticker:
    st.info("Enter a valid stock ticker in the sidebar.")
    st.stop()

if refresh:
    load_stock_data.clear()

# ---------------------------- Load and prepare -------------------------------
try:
    with st.spinner(f"Downloading historical data for {ticker}..."):
        stock_data = load_stock_data(ticker, period)
except Exception as error:
    st.error(f"Could not load stock data: {error}")
    st.markdown(
        "Check the ticker symbol. For Indian NSE stocks, add `.NS` "
        "(for example, `TCS.NS`). For BSE listings, Yahoo Finance symbols often use `.BO`."
    )
    st.stop()

X, y = create_supervised_data(stock_data)
if len(X) < 50:
    st.error("There are not enough usable rows after feature engineering.")
    st.stop()

# Chronological split: never shuffle time-series observations.
split_index = int(len(X) * 0.80)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

if len(X_train) < 30 or len(X_test) < 10:
    st.error("The selected date range does not provide enough training/testing data.")
    st.stop()

# ---------------------------- Overview ---------------------------------------
latest_close = float(stock_data["Close"].iloc[-1])
previous_close = float(stock_data["Close"].iloc[-2])
change = latest_close - previous_close
change_pct = (change / previous_close * 100) if previous_close else 0.0

m1, m2, m3, m4 = st.columns(4)
m1.metric("Latest adjusted close", f"{latest_close:,.2f}", f"{change:+,.2f} ({change_pct:+.2f}%)")
m2.metric("Data points", f"{len(stock_data):,}")
m3.metric("Training rows", f"{len(X_train):,}")
m4.metric("Testing rows", f"{len(X_test):,}")

st.caption(
    f"Ticker: **{ticker}** · Latest available observation: "
    f"**{stock_data.index[-1].date()}** · Prices are adjusted historical prices."
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Market overview", "🤖 Model comparison", "🔮 Forecast", "📁 Data"]
)

# ---------------------------- Historical chart ------------------------------
with tab1:
    st.subheader(f"{ticker} — historical adjusted closing price")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=stock_data.index,
            y=stock_data["Close"],
            mode="lines",
            name="Adjusted close",
            line=dict(width=2),
        )
    )
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Price",
        hovermode="x unified",
        template="plotly_white",
        height=480,
    )
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        volume_fig = go.Figure()
        volume_fig.add_trace(
            go.Bar(x=stock_data.index, y=stock_data["Volume"], name="Volume")
        )
        volume_fig.update_layout(
            title="Trading volume",
            xaxis_title="Date",
            yaxis_title="Volume",
            template="plotly_white",
            height=350,
        )
        st.plotly_chart(volume_fig, use_container_width=True)
    with right:
        moving = pd.DataFrame(index=stock_data.index)
        moving["Close"] = stock_data["Close"]
        moving["5-day average"] = moving["Close"].rolling(5).mean()
        moving["20-day average"] = moving["Close"].rolling(20).mean()
        ma_fig = go.Figure()
        for column in moving.columns:
            ma_fig.add_trace(
                go.Scatter(x=moving.index, y=moving[column], mode="lines", name=column)
            )
        ma_fig.update_layout(
            title="Closing price and moving averages",
            xaxis_title="Date",
            yaxis_title="Price",
            template="plotly_white",
            height=350,
        )
        st.plotly_chart(ma_fig, use_container_width=True)

# ---------------------------- Train and evaluate -----------------------------
@st.cache_resource(show_spinner=False)
def fit_models(model_key, x_train, y_train):
    trained = {}
    for model_name, model in build_models().items():
        model.fit(x_train, y_train)
        trained[model_name] = model
    return trained


# Data hash-like key ensures models refresh when the selected ticker/history changes.
model_key = (
    ticker,
    period,
    str(stock_data.index[0].date()),
    str(stock_data.index[-1].date()),
    len(X_train),
)
with st.spinner("Training and evaluating machine-learning models..."):
    trained_models = fit_models(model_key, X_train, y_train)

predictions = {}
metric_rows = []
for model_name, model in trained_models.items():
    prediction = model.predict(X_test)
    predictions[model_name] = prediction
    row = {"Model": model_name, **calculate_metrics(y_test, prediction)}
    metric_rows.append(row)

metrics_df = pd.DataFrame(metric_rows).sort_values("RMSE").reset_index(drop=True)
best_model_name = str(metrics_df.iloc[0]["Model"])
# Refit the selected model on all available labeled observations before forecasting.
best_model = clone(trained_models[best_model_name])
best_model.fit(X, y)

with tab2:
    st.subheader("Model performance on unseen, later dates")
    st.caption(
        "Models are trained on the earliest 80% of observations and evaluated "
        "on the latest 20%. Lower MAE/RMSE is better; higher R² is generally better."
    )
    st.dataframe(
        metrics_df.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "R²": "{:.4f}"}),
        use_container_width=True,
        hide_index=True,
    )
    st.success(f"Lowest test RMSE in this run: **{best_model_name}**")

    selected_model_name = st.selectbox(
        "View test predictions for",
        list(trained_models.keys()),
        index=list(trained_models.keys()).index(best_model_name),
        key="evaluation_model",
    )
    selected_predictions = predictions[selected_model_name]
    comparison = pd.DataFrame(
        {
            "Actual": y_test.values,
            "Predicted": selected_predictions,
        },
        index=y_test.index,
    )
    comparison.index.name = "Feature date (prediction is for next available trading session)"

    compare_fig = go.Figure()
    compare_fig.add_trace(
        go.Scatter(x=comparison.index, y=comparison["Actual"], mode="lines", name="Actual next close")
    )
    compare_fig.add_trace(
        go.Scatter(x=comparison.index, y=comparison["Predicted"], mode="lines", name="Predicted next close")
    )
    compare_fig.update_layout(
        title=f"Actual vs predicted — {selected_model_name}",
        xaxis_title="Feature date",
        yaxis_title="Price",
        hovermode="x unified",
        template="plotly_white",
        height=450,
    )
    st.plotly_chart(compare_fig, use_container_width=True)

    st.markdown("**Prediction sample**")
    st.dataframe(comparison.tail(20).style.format("{:.2f}"), use_container_width=True)

with tab3:
    st.subheader("Experimental future forecast")
    st.write(
        f"Forecast generated using **{best_model_name}**, selected because it had "
        "the lowest RMSE on the chronological holdout set."
    )
    st.warning(
        "Forecasts beyond the next session are recursive estimates: earlier predictions "
        "are reused as inputs. Uncertainty compounds with each step. Business-day dates "
        "do not account for exchange holidays."
    )
    try:
        forecast_df = forecast_future(
            best_model,
            stock_data["Close"],
            forecast_days,
        )
        forecast_fig = go.Figure()
        recent_history = stock_data["Close"].tail(90)
        forecast_fig.add_trace(
            go.Scatter(
                x=recent_history.index,
                y=recent_history.values,
                mode="lines",
                name="Historical close",
            )
        )
        forecast_fig.add_trace(
            go.Scatter(
                x=forecast_df["Forecast Date"],
                y=forecast_df["Predicted Close"],
                mode="lines+markers",
                name="Forecast",
                line=dict(dash="dash", width=3),
            )
        )
        forecast_fig.update_layout(
            title=f"{ticker} — historical prices and forecast",
            xaxis_title="Date",
            yaxis_title="Price",
            hovermode="x unified",
            template="plotly_white",
            height=470,
        )
        st.plotly_chart(forecast_fig, use_container_width=True)
        st.dataframe(
            forecast_df.style.format({"Predicted Close": "{:,.2f}"}),
            use_container_width=True,
            hide_index=True,
        )

        csv = forecast_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download forecast CSV",
            data=csv,
            file_name=f"{ticker.replace('.', '_')}_forecast.csv",
            mime="text/csv",
        )
    except Exception as error:
        st.error(f"Forecast could not be generated: {error}")

with tab4:
    st.subheader("Historical dataset")
    st.write("The table below contains the latest downloaded observations.")
    display_columns = [
        column for column in ["Open", "High", "Low", "Close", "Volume"]
        if column in stock_data.columns
    ]
    st.dataframe(
        stock_data[display_columns].tail(100).sort_index(ascending=False),
        use_container_width=True,
    )

    st.download_button(
        "⬇️ Download historical data CSV",
        data=stock_data[display_columns].to_csv(index=True).encode("utf-8"),
        file_name=f"{ticker.replace('.', '_')}_historical_data.csv",
        mime="text/csv",
    )

# ---------------------------- Footer -----------------------------------------
st.divider()
st.caption(
    "Disclaimer: This project is for learning and demonstration only. "
    "It does not guarantee future prices or provide investment recommendations. "
    "Market prices are affected by news, events, liquidity, sentiment and many factors "
    "not represented in this model."
)
