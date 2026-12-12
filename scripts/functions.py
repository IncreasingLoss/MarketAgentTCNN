import numpy as np
import pandas as pd 
import torch.nn as nn
import torch, os, sys
from pathlib import Path
base_path = Path.cwd().parents[0]


def load_data(data_path: Path):
    main_df = pd.DataFrame()
    for csv_path in data_path.iterdir():
        df = pd.read_csv(csv_path)
        df["Available"] = df[["Open","High","Low","Close","Volume"]].notna().all(axis=1)
        df["Name"] = csv_path.stem
        main_df = pd.concat([main_df, df], ignore_index=True)
    return main_df

######################
# Trend Indicators
######################
def SMA(df: pd.DataFrame, numbers: list):
    for x in numbers:
        df[f"sma_{x}"] = (
            df.groupby("Name")["Close"]
            .rolling(window=x)
            .sum()
            .reset_index(level=0, drop=True) / x)
    return df

def EMA_RATIO(df:pd.DataFrame, short:int, long:int):
    df[f"EMA_{short}"] = (df.groupby('Name')['Close']
                        .ewm(span=short).mean()
                        .reset_index(level=0, drop=True))
    df[f"EMA_{long}"] = (df.groupby('Name')['Close']
                                .ewm(span=long).mean()
                                .reset_index(level=0, drop=True))
    
    df[f"ema_ratio"] = df[f"EMA_{short}"] / df[f"EMA_{long}"]
    df.drop(columns=[f"EMA_{short}", f"EMA_{long}"], inplace=True)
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

    df = df.sort_values([group_col, "Date"]).reset_index(drop=True)
    res = (df.groupby(group_col, group_keys=False)[["High", "Low", "Close"]]
             .apply(_adx_single))
    df[["adx", "adx_dir"]] = res
    return df

def AROON(df:pd.DataFrame, length:int = 25):
    df["min_aroon_x"] = df.groupby('Name').rolling(window=length).apply(np.argmin)+1
    df["max_aroon_x"] = df.groupby('Name').rolling(window=length).apply(np.argmax)+1
    df["aroon_up"] = (length-df["max_aroon_x"])/length
    df["aroon_down"] = (length-df["min_aroon_x"])/length
    df.drop(columns=['max_aroon_x', 'min_aroon_x'], inplace=True)    

######################
# Momentum-Indicators
######################

def RSI(df:pd.DataFrame, length:int = 14):
    delta = df.groupby("Name")["Close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1/length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1/length, adjust=False, min_periods=length).mean()
    rs = avg_gain/avg_loss
    df['rsi'] = 100- (100/(1+rs))
    return df

def MACD(df: pd.DataFrame, signal: int = 9, short: int = 12, long: int = 26):
    ema_short = (df.groupby('Name')['Close']
                        .ewm(span=short).mean()
                        .reset_index(level=0, drop=True))
    ema_long = (df.groupby('Name')['Close']
                            .ewm(span=long).mean()
                            .reset_index(level=0, drop=True))
    df["macd_line"] = ema_short - ema_long
    signal_line = (df.groupby('Name')["macd_line"]
                        .ewm(span=signal).mean()
                        .reset_index(level=0, drop=True))

    df["macd_hist"] = df["macd_line"] - signal_line
    return df

def PERCENTAGE_K(df:pd.DataFrame, length:int=14):
    minK = df.groupby('Name').rolling(length)['Close'].min()
    maxK = df.groupby('Name').rolling(length)['Close'].max()
    df["%K"] = ((df['Close']-minK) / (maxK-minK)) * 100
    return df

def ROC(df: pd.DataFrame, length: int = 10):
    close_shifted = df.groupby('Name')['Close'].transform(lambda s: s.shift(-length))
    close_shifted_2x = df.groupby('Name')['Close'].transform(lambda s: s.shift(-length * 2))
    df[f'roc_{length}'] = 100 * ((df['Close'] - close_shifted) / close_shifted)
    df[f'roc_{length * 2}'] = 100 * ((df['Close'] - close_shifted_2x) / close_shifted_2x)
    return df

########################
# Volatility Indicators
########################

def ATR_PRICE(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    h, l, c = df["High"], df["Low"], df["Close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)

    atr = (df.groupby("Name")
           .apply(lambda g: pd.Series(
               pd.concat([
                   g["High"] - g["Low"],
                   (g["High"] - g["Close"].shift(1)).abs(),
                   (g["Low"] - g["Close"].shift(1)).abs()
               ], axis=1).max(axis=1)
               .ewm(alpha=1/length, adjust=False, min_periods=length).mean(),
               index=g.index))
           .reset_index(level=0, drop=True))

    df["atr_price"] = atr / df["Close"]
    return df


def BOLLINGER_PCTB(df: pd.DataFrame, length: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    mid = (df.groupby("Name")["Close"].rolling(window=length).mean()
            .reset_index(level=0, drop=True))
    std = (df.groupby("Name")["Close"].rolling(window=length).std()
           .reset_index(level=0, drop=True))

    upper = mid + num_std * std
    lower = mid - num_std * std

    df["bollinger_pctb"] = (df["Close"] - lower) / (upper - lower)
    return df


def BOLLINGER_BANDS(df: pd.DataFrame, number: int = 12, numberstd: int = 1) -> pd.DataFrame:
    df[f"bollinger_middle"] = (df.groupby("Name")["Close"]
        .rolling(window=number)
        .sum()
        .reset_index(level=0, drop=True) / number)
    std = (df.groupby("Name")["Close"]
        .rolling(window=number)
        .std(ddof=0))
    df[f"bollinger_low"] = df[f"bollinger_middle"] - numberstd*std
    df[f"bollinger_high"] = df[f"bollinger_middle"] + numberstd*std
    return df


def REALIZED_VOLATILITY(df: pd.DataFrame, length: int = 20) -> pd.DataFrame:
    returns = df.groupby("Name")["Close"].pct_change()
    df["realized_vol"] = (
        returns
        .rolling(window=length)
        .std(ddof=0)
        .reset_index(level=0, drop=True)
    )
    return df

###################
# VOLUME Indicators
###################

def VOLUME_ZSCORE(df: pd.DataFrame, length: int = 20) -> pd.DataFrame:
    vol_mean = (
        df.groupby("Name")["Volume"]
        .rolling(window=length)
        .mean()
        .reset_index(level=0, drop=True)
    )
    vol_std = (
        df.groupby("Name")["Volume"]
        .rolling(window=length)
        .std(ddof=0)
        .reset_index(level=0, drop=True)
    )
    df["volume_zscore"] = (df["Volume"] - vol_mean) / vol_std
    return df


def MFI(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    tp_change = df.groupby("Name")["Close"].apply(lambda s: (s + (s.shift(1))) / 2) # Simplified: usually TP is just shifted
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    
    tp_change = tp - tp.shift(1)
    pos_flow = np.where(tp_change > 0, tp_change * df["Volume"], 0)
    neg_flow = np.where(tp_change < 0, tp_change * df["Volume"], 0)
    
    pos_flow = df.groupby("Name").apply(lambda g: pd.Series(g["Volume"] * np.where(g["Close"] - g["Close"].shift(1) > 0, g["Close"] - g["Close"].shift(1), 0), index=g.index))
    neg_flow = df.groupby("Name").apply(lambda g: pd.Series(g["Volume"] * np.where(g["Close"] - g["Close"].shift(1) < 0, g["Close"] - g["Close"].shift(1), 0), index=g.index))
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    tp_change = df.groupby("Name")["Close"].diff()
    
    tp_prev = tp.shift(1)
    tp_diff = tp - tp_prev
    
    pos_flow = np.where(tp_diff > 0, tp * df["Volume"], 0)
    neg_flow = np.where(tp_diff < 0, -tp * df["Volume"], 0) 
   
    pos_flow = df.groupby("Name").apply(lambda g: 
        pd.Series(np.where(g["Close"] > g["Close"].shift(1), 
                           (g["High"] + g["Low"] + g["Close"]) / 3 * g["Volume"], 0), 
                  index=g.index)
    )
    neg_flow = df.groupby("Name").apply(lambda g: 
        pd.Series(np.where(g["Close"] < g["Close"].shift(1), 
                           (g["High"] + g["Low"] + g["Close"]) / 3 * g["Volume"], 0), 
                  index=g.index)
    )
    
    avg_pos = (df.groupby("Name")["Volume"].transform(lambda s: s) * 0) # Placeholder
    # Corrected calculation:
    pos_flow = df.groupby("Name").apply(lambda g: 
        pd.Series(np.where(g["Close"] > g["Close"].shift(1), 
                           ((g["High"] + g["Low"] + g["Close"]) / 3) * g["Volume"], 0), 
                  index=g.index)
    )
    neg_flow = df.groupby("Name").apply(lambda g: 
        pd.Series(np.where(g["Close"] < g["Close"].shift(1), 
                           ((g["High"] + g["Low"] + g["Close"]) / 3) * g["Volume"], 0), 
                  index=g.index)
    )
    
    avg_pos = pos_flow.rolling(window=length).sum()
    avg_neg = neg_flow.rolling(window=length).sum()
    
    mf = avg_pos / (avg_pos + avg_neg)
    df["mfi"] = 100 - (100 / (1 + mf))
    return df


def MFI(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    tp_change = df.groupby("Name")["Close"].diff()
    
    # Positive Money Flow
    pos_flow = np.where(tp_change > 0, tp * df["Volume"], 0)
    # Negative Money Flow
    neg_flow = np.where(tp_change < 0, tp * df["Volume"], 0)
    
    pos_flow = pd.Series(pos_flow, index=df.index)
    neg_flow = pd.Series(neg_flow, index=df.index)
    
    # Groupby rolling sum
    avg_pos = (
        df.groupby("Name").apply(lambda g: pd.Series(
            np.where(g["Close"] > g["Close"].shift(1), 
                     ((g["High"] + g["Low"] + g["Close"]) / 3) * g["Volume"], 0), 
            index=g.index
        ).rolling(window=length).sum())
        .reset_index(level=0, drop=True)
    )
    
    avg_neg = (
        df.groupby("Name").apply(lambda g: pd.Series(
            np.where(g["Close"] < g["Close"].shift(1), 
                     ((g["High"] + g["Low"] + g["Close"]) / 3) * g["Volume"], 0), 
            index=g.index
        ).rolling(window=length).sum())
        .reset_index(level=0, drop=True)
    )
    
    mf = avg_pos / (avg_pos + avg_neg)
    df["mfi"] = 100 - (100 / (1 + mf))
    return df



def CMF(df: pd.DataFrame, length: int = 20) -> pd.DataFrame:
    close_diff = df.groupby("Name")["Close"].diff()
    up_vol = np.where(close_diff > 0, df["Volume"], 0)
    down_vol = np.where(close_diff < 0, df["Volume"], 0)
    
    up_vol = pd.Series(up_vol, index=df.index)
    down_vol = pd.Series(down_vol, index=df.index)
    
    # Rolling sums per group
    sum_up = (
        df.groupby("Name").apply(lambda g: pd.Series(
            np.where(g["Close"] > g["Close"].shift(1), g["Volume"], 0), 
            index=g.index
        ).rolling(window=length).sum())
        .reset_index(level=0, drop=True)
    )
    
    sum_down = (
        df.groupby("Name").apply(lambda g: pd.Series(
            np.where(g["Close"] < g["Close"].shift(1), g["Volume"], 0), 
            index=g.index
        ).rolling(window=length).sum())
        .reset_index(level=0, drop=True)
    )
    
    cmf = 100 * (sum_up - sum_down) / (sum_up + sum_down)
    df["cmf"] = cmf
    return df

##########################
# PRICE ACTION Indicators
##########################

def LOG_RETURN(df: pd.DataFrame) -> pd.DataFrame:
    df["log_return"] = df.groupby("Name")["Close"].apply(lambda s: np.log(s / s.shift(1)))
    return df

def CANDLE_BODY_RANGE(df: pd.DataFrame) -> pd.DataFrame:
    body = df["Close"] - df["Open"]
    range_ = df["High"] - df["Low"]
    df["candle_body_range"] = body / range_
    return df

def DISTANCE_52W_HIGH(df: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    max_close = (
        df.groupby("Name")["Close"]
        .rolling(window=window)
        .max()
        .reset_index(level=0, drop=True)
    )
    df["dist_52w_high"] = df["Close"] / max_close - 1
    return df