"""Technical indicator computation, sentiment integration, and sequence preparation."""

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


def calculate_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Computes technical analysis indicators on OHLCV stock data.

    Indicators:
        - SMA_50, SMA_200: Simple Moving Averages
        - EMA_20: Exponential Moving Average
        - RSI: 14-period Relative Strength Index
        - MACD_line, MACD_signal, MACD_hist: Moving Average Convergence Divergence
        - BB_high, BB_low, BB_width: Bollinger Bands
        - OBV: On-Balance Volume
        - Pct_Change: Daily Percentage Price Change (%)

    Returns:
        DataFrame with added indicators and NaN rows dropped.
    """
    # Rows without a price cannot be used for indicators
    data = df.dropna(subset=["Close"]).copy()
    close = data["Close"]

    # 1. Daily Percentage Return
    data["Pct_Change"] = close.pct_change(fill_method=None) * 100.0

    # 2. Moving Averages
    data["SMA_50"] = close.rolling(window=50, min_periods=1).mean()
    data["SMA_200"] = close.rolling(window=200, min_periods=1).mean()
    data["EMA_20"] = close.ewm(span=20, adjust=False).mean()

    # 3. RSI (14 periods)
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -1 * delta.clip(upper=0)
    avg_gain = gain.rolling(window=14, min_periods=1).mean()
    avg_loss = loss.rolling(window=14, min_periods=1).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    data["RSI"] = 100 - (100 / (1 + rs))

    # 4. MACD (12-period EMA - 26-period EMA)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    data["MACD_line"] = ema_12 - ema_26
    data["MACD_signal"] = data["MACD_line"].ewm(span=9, adjust=False).mean()
    data["MACD_hist"] = data["MACD_line"] - data["MACD_signal"]

    # 5. Bollinger Bands (20 periods, 2 standard deviations)
    rolling_mean_20 = close.rolling(window=20, min_periods=1).mean()
    rolling_std_20 = close.rolling(window=20, min_periods=1).std().fillna(0)
    data["BB_high"] = rolling_mean_20 + (2 * rolling_std_20)
    data["BB_low"] = rolling_mean_20 - (2 * rolling_std_20)
    data["BB_width"] = (data["BB_high"] - data["BB_low"]) / (rolling_mean_20 + 1e-9)

    # 6. On-Balance Volume (OBV)
    direction = np.where(
        close > close.shift(1), 1, np.where(close < close.shift(1), -1, 0)
    )
    data["OBV"] = (direction * data["Volume"]).fillna(0).cumsum()
    
    # 7. Exogenous Variable: SP500_Close
    # If the feature is missing or entirely empty (e.g. failed ^GSPC download),
    # fall back to Close so no feature column is all-NaN.
    if "SP500_Close" not in data.columns or data["SP500_Close"].isna().all():
        if "SP500_Close" in data.columns:
            logger.warning("SP500_Close is empty; falling back to Close.")
        data["SP500_Close"] = close

    # Fill any initial rolling edge cases
    data.bfill(inplace=True)
    data.ffill(inplace=True)
    return data


def create_enhanced_dataset(
    stock_df: pd.DataFrame,
    daily_sentiment_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Merges technical indicators with daily sentiment scores.

    If daily_sentiment_df is missing or has missing trading days,
    neutral sentiment defaults (Avg_Sentiment=0, Sentiment_Ratio=0, News_Count=0)
    are filled smoothly.
    """
    enhanced = stock_df.copy()

    if daily_sentiment_df is None or daily_sentiment_df.empty:
        enhanced["Avg_Sentiment"] = 0.0
        enhanced["Sentiment_Ratio"] = 0.0
        enhanced["News_Count"] = 0
        return enhanced

    # Align dates
    sentiment_copy = daily_sentiment_df.copy()
    if not isinstance(sentiment_copy.index, pd.DatetimeIndex):
        if "Date" in sentiment_copy.columns:
            sentiment_copy["Date"] = pd.to_datetime(sentiment_copy["Date"])
            sentiment_copy.set_index("Date", inplace=True)

    sentiment_copy.index = pd.to_datetime(sentiment_copy.index)
    enhanced.index = pd.to_datetime(enhanced.index)

    merged = enhanced.join(sentiment_copy, how="left")

    # Fill missing sentiment attributes
    sentiment_cols = [
        "Avg_Sentiment",
        "Sentiment_Ratio",
        "News_Count",
        "Positive_Count",
        "Negative_Count",
        "Neutral_Count",
    ]
    if "Avg_Sentiment" not in merged.columns and "sentiment_score" in merged.columns:
        merged["Avg_Sentiment"] = merged["sentiment_score"]

    for col in sentiment_cols:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0.0)
        else:
            merged[col] = 0.0

    return merged


def prepare_time_series_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    sequence_length: int = 60,
    test_size: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, MinMaxScaler, pd.Index]:
    """Generates train/test sliding window sequences while preventing lookahead leakage.

    Fits the feature scaler strictly on the training set to mirror production
    real-time inference constraints.

    Returns:
        X_train (N_train, seq_len, num_features)
        X_test  (N_test, seq_len, num_features)
        y_train (N_train,)
        y_test  (N_test,)
        target_scaler (MinMaxScaler fitted on target column)
        test_dates (pd.Index corresponding to y_test)
    """
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Features missing from dataframe: {missing_cols}")

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataframe.")

    # Fail early with a clear message instead of an opaque model error
    used_cols = list(dict.fromkeys(feature_cols + [target_col]))
    values = df[used_cols].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad = [c for c in used_cols if not np.isfinite(df[c].to_numpy(dtype=float)).all()]
        raise ValueError(f"Non-finite values (NaN/inf) in columns: {bad}")

    # Sort chronologically
    df_sorted = df.sort_index().copy()

    total_samples = len(df_sorted)
    if total_samples <= sequence_length + 10:
        raise ValueError(
            f"Not enough data rows ({total_samples}) for sequence_length ({sequence_length})."
        )

    # Chronological train/test split index
    split_idx = int(total_samples * (1 - test_size))
    train_df = df_sorted.iloc[:split_idx]
    test_df = df_sorted.iloc[
        split_idx - sequence_length :
    ]  # include lookback for first test point

    # Fit scalers strictly on training data
    feature_scaler = MinMaxScaler(feature_range=(0, 1))
    feature_scaler.fit(train_df[feature_cols])

    target_scaler = MinMaxScaler(feature_range=(0, 1))
    target_scaler.fit(train_df[[target_col]])

    target_idx = feature_cols.index(target_col)

    # Transform features
    train_scaled = feature_scaler.transform(train_df[feature_cols])
    test_scaled = feature_scaler.transform(test_df[feature_cols])

    # Build sliding windows
    def _create_sequences(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for i in range(len(data) - sequence_length):
            xs.append(data[i : i + sequence_length])
            ys.append(data[i + sequence_length, target_idx])
        return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)

    X_train, y_train = _create_sequences(train_scaled)
    X_test, y_test = _create_sequences(test_scaled)

    test_dates = df_sorted.index[split_idx:]

    # Match length of dates with test labels
    test_dates = test_dates[: len(y_test)]

    logger.info(
        f"Prepared sequences: X_train={X_train.shape}, X_test={X_test.shape}, "
        f"features={len(feature_cols)}, target='{target_col}'"
    )

    return X_train, X_test, y_train, y_test, target_scaler, test_dates


# ---------------------------------------------------------------------------
# Stationary (return-based) sequence preparation
# ---------------------------------------------------------------------------
# Raw price levels are non-stationary: when the test period trades above the
# training range, MinMax-scaled inputs/targets leave [0, 1] and neural/kernel
# models cannot extrapolate. Modelling relative changes avoids the problem.

_LOG_RETURN_COLS = ("Close", "SP500_Close")
_TREND_RATIO_COLS = ("SMA_50", "SMA_200", "EMA_20", "BB_high", "BB_low")
_CLOSE_RELATIVE_COLS = ("MACD_line", "MACD_signal", "MACD_hist")


def make_stationary_features(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Converts level-based columns into scale-free, roughly stationary ones.

    - Close, SP500_Close  -> daily log return
    - SMA/EMA/Bollinger   -> log(Close / level), i.e. distance from trend
    - Volume              -> daily change in log volume
    - OBV                 -> daily OBV change relative to 20-day average volume
    - MACD family         -> value divided by Close
    - Everything else (RSI, BB_width, Pct_Change, sentiment) is kept as is.

    The first row is dropped because returns need a previous observation.
    """
    close = df["Close"].clip(lower=1e-9)
    out = pd.DataFrame(index=df.index)

    for col in feature_cols:
        if col in _LOG_RETURN_COLS:
            out[col] = np.log(df[col].clip(lower=1e-9)).diff()
        elif col in _TREND_RATIO_COLS:
            out[col] = np.log(close / df[col].clip(lower=1e-9))
        elif col == "Volume":
            out[col] = np.log1p(df[col].clip(lower=0)).diff()
        elif col == "OBV":
            avg_volume = df["Volume"].rolling(20, min_periods=1).mean() + 1e-9
            out[col] = df[col].diff() / avg_volume
        elif col in _CLOSE_RELATIVE_COLS:
            out[col] = df[col] / close
        else:
            out[col] = df[col]

    out = out.replace([np.inf, -np.inf], np.nan).iloc[1:]
    return out.ffill().fillna(0.0)


@dataclass
class SequenceBundle:
    """Train/test sequences plus everything needed to map predictions back to original units."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    target_scaler: MinMaxScaler
    test_dates: pd.Index
    actual: np.ndarray  # test targets in original units (price or % change)
    train_series: np.ndarray  # train targets in original units (for ARIMA)
    is_price: bool
    _prev_close: Optional[np.ndarray] = None  # previous-day close per test date

    def to_original(self, scaled_predictions: np.ndarray) -> np.ndarray:
        """Maps scaled model output back to original units.

        Price target: the model predicts the next-day log return, so the price is
        previous close * exp(predicted return). Percentage target: inverse scaling only.
        """
        values = self.target_scaler.inverse_transform(
            np.asarray(scaled_predictions).reshape(-1, 1)
        ).flatten()
        if self.is_price and self._prev_close is not None:
            return self._prev_close * np.exp(values)
        return values


def prepare_stationary_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    sequence_length: int = 60,
    test_size: float = 0.2,
) -> SequenceBundle:
    """Like prepare_time_series_sequences, but on stationary features.

    For the price target ('Close') the models learn next-day log returns, and
    predictions are rebuilt into prices from the previous actual close (one-step ahead,
    the same information the naive persistence baseline uses).
    """
    stationary = make_stationary_features(df.sort_index(), feature_cols)
    X_train, X_test, y_train, y_test, scaler, test_dates = prepare_time_series_sequences(
        stationary, feature_cols, target_col, sequence_length, test_size
    )

    ordered = df.sort_index()
    is_price = target_col == "Close"
    split_idx = int(len(stationary) * (1 - test_size))
    train_index = stationary.index[:split_idx]

    if is_price:
        actual = ordered["Close"].reindex(test_dates).to_numpy(dtype=float)
        train_series = ordered["Close"].reindex(train_index).to_numpy(dtype=float)
        prev_close = ordered["Close"].shift(1).reindex(test_dates).to_numpy(dtype=float)
    else:
        actual = ordered[target_col].reindex(test_dates).to_numpy(dtype=float)
        train_series = ordered[target_col].reindex(train_index).to_numpy(dtype=float)
        prev_close = None

    return SequenceBundle(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        target_scaler=scaler,
        test_dates=test_dates,
        actual=actual,
        train_series=train_series,
        is_price=is_price,
        _prev_close=prev_close,
    )
