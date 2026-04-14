import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

try:
    from sklearn.preprocessing import MinMaxScaler
    from tensorflow.keras import backend as K
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.models import Sequential

    HAS_TENSORFLOW = True
except Exception:
    HAS_TENSORFLOW = False

try:
    import xgboost as xgb

    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

try:
    from statsmodels.tsa.arima.model import ARIMA

    HAS_ARIMA = True
except Exception:
    HAS_ARIMA = False


def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    y_range = float(np.max(y_true) - np.min(y_true))
    accuracy = 0.0 if y_range == 0 else 1 - (rmse / y_range)
    return mae, rmse, accuracy


def make_plot(y_true, y_pred, title):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y_true, label="Actual", marker="o")
    ax.plot(y_pred, label="Predicted", marker="x")
    ax.set_title(title)
    ax.set_xlabel("Time")
    ax.set_ylabel("Demand")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    return fig


def create_lstm_sequences(data, lookback):
    x_data, y_data = [], []
    for i in range(len(data) - lookback):
        x_data.append(data[i : i + lookback])
        y_data.append(data[i + lookback])
    return np.array(x_data), np.array(y_data)


def run_models(df, run_lstm):
    df = df.sort_values("ORDERDATE")
    y = df["QUANTITYORDERED"].values
    x_time = np.arange(len(y)).reshape(-1, 1)

    split_idx = int(0.8 * len(y))
    y_train, y_test = y[:split_idx], y[split_idx:]
    x_train, x_test = x_time[:split_idx], x_time[split_idx:]

    results = []
    plots = {}

    baseline_models = {
        "Linear Regression": LinearRegression(),
        "SVR": SVR(),
        "Random Forest": RandomForestRegressor(random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    if HAS_XGBOOST:
        baseline_models["XGBoost"] = xgb.XGBRegressor(random_state=42)

    for model_name, model in baseline_models.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        mae, rmse, acc = evaluate_model(y_test, pred)
        results.append(
            {"Model": model_name, "MAE": mae, "RMSE": rmse, "Accuracy": acc}
        )
        plots[model_name] = make_plot(y_test, pred, f"{model_name}: Actual vs Predicted")

    if HAS_ARIMA:
        arima_model = ARIMA(y_train, order=(5, 1, 0))
        arima_fit = arima_model.fit()
        arima_pred = arima_fit.forecast(steps=len(y_test))
        mae, rmse, acc = evaluate_model(y_test, arima_pred)
        results.append({"Model": "ARIMA", "MAE": mae, "RMSE": rmse, "Accuracy": acc})
        plots["ARIMA"] = make_plot(y_test, arima_pred, "ARIMA: Actual vs Predicted")

    if run_lstm and HAS_TENSORFLOW:
        scaler = MinMaxScaler()
        y_scaled = scaler.fit_transform(y.reshape(-1, 1)).flatten()
        lookback = 10
        x_lstm_all, y_lstm_all = create_lstm_sequences(y_scaled, lookback)
        split_lstm = int(0.8 * len(x_lstm_all))
        x_lstm_train, x_lstm_test = x_lstm_all[:split_lstm], x_lstm_all[split_lstm:]
        y_lstm_train, y_lstm_test = y_lstm_all[:split_lstm], y_lstm_all[split_lstm:]

        x_lstm_train = x_lstm_train.reshape((x_lstm_train.shape[0], lookback, 1))
        x_lstm_test = x_lstm_test.reshape((x_lstm_test.shape[0], lookback, 1))

        K.clear_session()
        model_lstm = Sequential([LSTM(64, input_shape=(lookback, 1)), Dense(1)])
        model_lstm.compile(optimizer="adam", loss="mse")
        model_lstm.fit(x_lstm_train, y_lstm_train, epochs=10, batch_size=32, verbose=0)

        lstm_pred = model_lstm.predict(x_lstm_test, verbose=0).flatten()
        lstm_pred = scaler.inverse_transform(lstm_pred.reshape(-1, 1)).flatten()
        y_lstm_actual = scaler.inverse_transform(y_lstm_test.reshape(-1, 1)).flatten()

        mae, rmse, acc = evaluate_model(y_lstm_actual, lstm_pred)
        results.append({"Model": "LSTM", "MAE": mae, "RMSE": rmse, "Accuracy": acc})
        plots["LSTM"] = make_plot(y_lstm_actual, lstm_pred, "LSTM: Actual vs Predicted")

    return pd.DataFrame(results), plots


@st.cache_data
def load_data(file):
    return pd.read_csv(file, encoding="cp1252")


def main():
    st.set_page_config(page_title="Demand Forecasting Dashboard", layout="wide")
    st.title("Demand Forecasting Dashboard")
    st.caption("Web interface for your Batch-10 major project notebook")

    uploaded_file = st.file_uploader(
        "Upload CSV dataset (or use default sales_data_sample.csv)", type=["csv"]
    )

    if uploaded_file is not None:
        df = load_data(uploaded_file)
    else:
        df = load_data("sales_data_sample.csv")

    required_columns = {"ORDERDATE", "PRODUCTLINE", "QUANTITYORDERED"}
    if not required_columns.issubset(df.columns):
        st.error(
            "Dataset is missing required columns: ORDERDATE, PRODUCTLINE, QUANTITYORDERED"
        )
        st.stop()

    df["ORDERDATE"] = pd.to_datetime(df["ORDERDATE"], errors="coerce")
    df = df.dropna(subset=["ORDERDATE", "QUANTITYORDERED"])

    st.subheader("Data Preview")
    st.dataframe(df.head(10), use_container_width=True)

    all_product_lines = sorted(df["PRODUCTLINE"].dropna().unique().tolist())
    selected_product = st.selectbox("Select Product Line", all_product_lines)
    selected_df = df[df["PRODUCTLINE"] == selected_product].copy()

    st.write(f"Rows for `{selected_product}`: {len(selected_df)}")
    if len(selected_df) < 40:
        st.warning("This product line has fewer rows; model quality may be unstable.")

    run_lstm = st.checkbox(
        "Run LSTM (slower, requires TensorFlow)",
        value=False,
        disabled=not HAS_TENSORFLOW,
    )

    disabled_reasons = []
    if not HAS_XGBOOST:
        disabled_reasons.append("XGBoost unavailable")
    if not HAS_ARIMA:
        disabled_reasons.append("ARIMA unavailable")
    if not HAS_TENSORFLOW:
        disabled_reasons.append("TensorFlow unavailable")
    if disabled_reasons:
        st.info("Optional models disabled: " + ", ".join(disabled_reasons))

    if st.button("Run Forecasting", type="primary"):
        with st.spinner("Training models and generating forecasts..."):
            results_df, plots = run_models(selected_df, run_lstm=run_lstm)

        st.subheader("Model Performance")
        st.dataframe(
            results_df.sort_values("RMSE").reset_index(drop=True), use_container_width=True
        )

        st.subheader("Forecast Plots")
        for model_name in results_df["Model"]:
            st.markdown(f"**{model_name}**")
            st.pyplot(plots[model_name], use_container_width=True)


if __name__ == "__main__":
    main()
