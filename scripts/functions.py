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

def ADX(df:pd.DataFrame, length:int):
    pass