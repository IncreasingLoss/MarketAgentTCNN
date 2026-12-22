import numpy as np
import pandas as pd
from pathlib import Path

# Every function expects a long-format df, sorted by ["Name", "Date"] with a clean
# RangeIndex (load_data does this). Every rolling/ewm/shift runs per ticker.

#############################
# DATA FUNCTIONS
#############################

def load_data(data_path: Path) -> pd.DataFrame:
    frames = []
    for csv_path in sorted(Path(data_path).iterdir()):
        df = pd.read_csv(csv_path)
        df["Date"] = pd.to_datetime(df["Date"])
        df["Available"] = df[["Open", "High", "Low", "Close", "Volume"]].notna().all(axis=1)
        df["Name"] = csv_path.stem
        frames.append(df)
    main_df = pd.concat(frames, ignore_index=True)          # concat once, not in the loop
    return main_df.sort_values(["Name", "Date"]).reset_index(drop=True)


def _by(df: pd.DataFrame, s: pd.Series, fn):
    """Apply fn to series s separately for each ticker; result aligns with df's index."""
    return s.groupby(df["Name"]).transform(fn)


def _safe(s: pd.Series) -> pd.Series:
    return s.replace([np.inf, -np.inf], np.nan)


######################
# Trend Indicators
######################

def SMA(df: pd.DataFrame, numbers: list) -> pd.DataFrame:
    for x in numbers:
        df[f"sma_{x}"] = _by(df, df["Close"], lambda s: s.rolling(x).mean())
    return df


def SMA_RATIO(df: pd.DataFrame, short: int = 10, long: int = 50) -> pd.DataFrame:
    s = _by(df, df["Close"], lambda s: s.rolling(short).mean())
    l = _by(df, df["Close"], lambda s: s.rolling(long).mean())
    df[f"sma_ratio_{short}_{long}"] = s / l - 1
    return df


def PRICE_VS_SMA(df: pd.DataFrame, length: int = 200) -> pd.DataFrame:
    sma = _by(df, df["Close"], lambda s: s.rolling(length).mean())
    df[f"dist_sma_{length}"] = df["Close"] / sma - 1
    return df


def EMA_RATIO(df: pd.DataFrame, short: int = 12, long: int = 26) -> pd.DataFrame:
    e_s = _by(df, df["Close"], lambda s: s.ewm(span=short, adjust=False).mean())
    e_l = _by(df, df["Close"], lambda s: s.ewm(span=long, adjust=False).mean())
    df["ema_ratio"] = e_s / e_l - 1
    return df

def ADX(df: pd.DataFrame, length: int = 14, group_col: str = "Name") -> pd.DataFrame:
    def _adx_single(g: pd.DataFrame) -> pd.DataFrame:
        h, l, c = g["High"], g["Low"], g["Close"]
        prev_c = c.shift(1)
        up_move = h - h.shift(1)
        down_move = l.shift(1) - l
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
        tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        a = 1 / length
        atr = tr.ewm(alpha=a, adjust=False, min_periods=length).mean()
        plus_di = 100 * pd.Series(plus_dm, index=g.index).ewm(alpha=a, adjust=False, min_periods=length).mean() / atr
        minus_di = 100 * pd.Series(minus_dm, index=g.index).ewm(alpha=a, adjust=False, min_periods=length).mean() / atr
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
        adx = dx.ewm(alpha=a, adjust=False, min_periods=length).mean()
        return pd.DataFrame({"adx": adx / 100,
                             "adx_dir": (plus_di - minus_di) / 100}, index=g.index)
    res = df.groupby(group_col, group_keys=False)[["High", "Low", "Close"]].apply(_adx_single)
    df[["adx", "adx_dir"]] = res
    return df

def AROON(df: pd.DataFrame, length: int = 25) -> pd.DataFrame:
    # position of the highest / lowest close inside the window (0 = oldest, length-1 = today)
    pos_max = _by(df, df["Close"], lambda s: s.rolling(length).apply(np.argmax, raw=True))
    pos_min = _by(df, df["Close"], lambda s: s.rolling(length).apply(np.argmin, raw=True))
    df["aroon_up"] = (pos_max + 1) / length        # 1.0 = new high today
    df["aroon_down"] = (pos_min + 1) / length      # 1.0 = new low today
    df["aroon_osc"] = df["aroon_up"] - df["aroon_down"]
    return df

######################
# Momentum Indicators
######################

def RSI(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    delta = df.groupby("Name")["Close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = _by(df, gain, lambda s: s.ewm(alpha=1 / length, adjust=False, min_periods=length).mean())
    avg_loss = _by(df, loss, lambda s: s.ewm(alpha=1 / length, adjust=False, min_periods=length).mean())
    rs = avg_gain / avg_loss
    df["rsi"] = (100 - 100 / (1 + rs)) / 100
    return df


def MACD(df: pd.DataFrame, signal: int = 9, short: int = 12, long: int = 26) -> pd.DataFrame:
    ema_s = _by(df, df["Close"], lambda s: s.ewm(span=short, adjust=False).mean())
    ema_l = _by(df, df["Close"], lambda s: s.ewm(span=long, adjust=False).mean())
    macd_raw = ema_s - ema_l
    sig = _by(df, macd_raw, lambda s: s.ewm(span=signal, adjust=False).mean())
    df["macd_line"] = macd_raw / df["Close"]
    df["macd_hist"] = (macd_raw - sig) / df["Close"]
    return df


def PERCENTAGE_K(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    low_min = _by(df, df["Low"], lambda s: s.rolling(length).min())
    high_max = _by(df, df["High"], lambda s: s.rolling(length).max())
    df["stoch_k"] = _safe((df["Close"] - low_min) / (high_max - low_min))      # 0..1
    return df


def ROC(df: pd.DataFrame, length: int = 10) -> pd.DataFrame:
    for n in (length, length * 2):
        past = df.groupby("Name")["Close"].shift(n)                            # past, not future
        df[f"roc_{n}"] = df["Close"] / past - 1
    return df

########################
# Volatility Indicators
########################

def ATR_PRICE(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    prev_c = df.groupby("Name")["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"],
                    (df["High"] - prev_c).abs(),
                    (df["Low"] - prev_c).abs()], axis=1).max(axis=1)
    atr = _by(df, tr, lambda s: s.ewm(alpha=1 / length, adjust=False, min_periods=length).mean())
    df["atr_price"] = atr / df["Close"]
    return df


def BOLLINGER(df: pd.DataFrame, length: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    mid = _by(df, df["Close"], lambda s: s.rolling(length).mean())
    std = _by(df, df["Close"], lambda s: s.rolling(length).std(ddof=0))
    upper, lower = mid + num_std * std, mid - num_std * std
    df["bollinger_pctb"] = _safe((df["Close"] - lower) / (upper - lower))
    df["bollinger_bw"] = _safe((upper - lower) / mid)
    return df


def REALIZED_VOLATILITY(df: pd.DataFrame, length: int = 20) -> pd.DataFrame:
    ret = df["Close"] / df.groupby("Name")["Close"].shift(1) - 1
    df["realized_vol"] = _by(df, ret, lambda s: s.rolling(length).std(ddof=0))
    return df

###################
# Volume Indicators
###################

def VOLUME_ZSCORE(df: pd.DataFrame, length: int = 20) -> pd.DataFrame:
    mean = _by(df, df["Volume"], lambda s: s.rolling(length).mean())
    std = _by(df, df["Volume"], lambda s: s.rolling(length).std(ddof=0))
    df["volume_zscore"] = _safe((df["Volume"] - mean) / std)
    return df


def MFI(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    flow = tp * df["Volume"]
    tp_diff = tp.groupby(df["Name"]).diff()
    pos = pd.Series(np.where(tp_diff > 0, flow, 0.0), index=df.index)
    neg = pd.Series(np.where(tp_diff < 0, flow, 0.0), index=df.index)
    pos_sum = _by(df, pos, lambda s: s.rolling(length).sum())
    neg_sum = _by(df, neg, lambda s: s.rolling(length).sum())
    df["mfi"] = _safe(pos_sum / (pos_sum + neg_sum))                           # 0..1
    return df


def CMF(df: pd.DataFrame, length: int = 20) -> pd.DataFrame:
    rng = (df["High"] - df["Low"]).replace(0, np.nan)
    mfm = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / rng       # -1..1
    mfv = (mfm * df["Volume"]).fillna(0)
    num = _by(df, mfv, lambda s: s.rolling(length).sum())
    den = _by(df, df["Volume"], lambda s: s.rolling(length).sum())
    df["cmf"] = _safe(num / den)                                               # -1..1
    return df

##########################
# PRICE ACTION Indicators
##########################

def LOG_RETURN(df: pd.DataFrame) -> pd.DataFrame:
    df["log_return"] = np.log(df["Close"] / df.groupby("Name")["Close"].shift(1))
    return df


def CANDLE_BODY_RANGE(df: pd.DataFrame) -> pd.DataFrame:
    rng = (df["High"] - df["Low"]).replace(0, np.nan)
    df["candle_body_range"] = (df["Close"] - df["Open"]) / rng
    return df

def DISTANCE_52W_HIGH(df: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    max_close = _by(df, df["Close"], lambda s: s.rolling(window).max())
    df["dist_52w_high"] = df["Close"] / max_close - 1
    return df

####################################################
# data train val test splitting functions and labels
####################################################

def data_split(df, ratios=(0.7, 0.15, 0.15), train_start=None, skip_days=7):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    if train_start:
        df = df[df["Date"] >= pd.to_datetime(train_start)]

    start, end = df["Date"].min(), df["Date"].max()
    total = (end - start).days
    train_end = start + pd.Timedelta(days=int(ratios[0] * total))
    val_end = train_end + pd.Timedelta(days=int(ratios[1] * total))
    skip = pd.Timedelta(days=skip_days)

    df_train = df[df["Date"] < train_end - skip]                            # purge end of train
    df_val = df[(df["Date"] >= train_end) & (df["Date"] < val_end - skip)]  # purge end of val
    df_test = df[df["Date"] >= val_end]
    return df_train, df_val, df_test

def create_labels(df: pd.DataFrame, horizon: int = 5, vol_len: int = 20, k: float = 0.5) -> pd.DataFrame:
    close_g = df.groupby("Name")["Close"]
    fwd_ret = close_g.shift(-horizon) / df["Close"] - 1                  

    daily_ret = df["Close"] / close_g.shift(1) - 1
    daily_vol = daily_ret.groupby(df["Name"]).transform(lambda s: s.rolling(vol_len).std())  # past only

    df["fwd_ret"] = fwd_ret
    df["strength"] = (fwd_ret / (daily_vol * np.sqrt(horizon))).clip(-3, 3)
    df["label"] = np.select([df["strength"] > k, df["strength"] < -k], [2, 0], default=1)  # 0 sell, 1 hold, 2 buy
    df["label"] = df["label"].round().astype(int)
    df.loc[df["strength"].isna(), "label"] = np.nan                      # last `horizon` rows, warm-up rows
    return df

######################################################
# pytorch setup
######################################################
import torch 
def balanced_accuracy(preds, labels, num_classes=3):
    recalls = []
    for c in range(num_classes):
        mask = labels == c
        if mask.any():                                    # skip classes missing from this set
            recalls.append((preds[mask] == c).float().mean())
    return torch.stack(recalls).mean().item()

def fit_zscore(df_train, features):
    mu = df_train[features].mean()
    sd = df_train[features].std() + 1e-8
    return mu, sd

def apply_zscore(df, features, mu, sd, clip=5.0):
    df = df.copy()
    df[features] = ((df[features] - mu) / sd).clip(-clip, clip)
    return df

FEATURE_COLS = [
    "sma_shorter_ratio", "sma_short_ratio", "sma_long_ratio", "ema_ratio",
    "adx", "adx_dir",
    "aroon_up", "aroon_down", "aroon_osc",
    "rsi", "macd_line", "macd_hist", "stoch_k",
    "roc_10", "roc_20",
    "atr_price", "bollinger_pctb", "bollinger_bw", "realized_vol",
    "volume_zscore", "mfi", "cmf",
    "log_return", "candle_body_range",
]