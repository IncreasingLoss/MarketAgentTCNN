"""
download_real_training_data.py

Downloads, cleans, and caches real-world market data for NEAT fine-tuning.
Uses yfinance to batch-download a curated list of ~200 global tickers,
ensuring auto-adjusted prices (splits/dividends) and saving to local CSVs.
"""

import pandas as pd
import yfinance as yf
from pathlib import Path
from typing import cast

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
CACHE_DIR = Path("real_market_data")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 6 years of data (approx 1500 trading days) 
# Ensures enough history for the 300-day warmup + training cycles.
START_DATE = "2015-01-01"
END_DATE = "2025-01-01"

# ==============================================================================
# 2. CURATED TICKER UNIVERSE (~200 Tickers)
# ==============================================================================

TICKER_UNIVERSE = {
    "Tech_Growth": [
        "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "AMD",
        "CRM", "NFLX", "ADBE", "ORCL", "QCOM", "CSCO", "INTC", "IBM", "TXN", "AMAT",
        "MU", "LRCX", "KLAC", "SNPS", "CDNS", "PANW", "CRWD", "NOW", "WDAY", "TEAM",
        "INTU", "ADSK", "ROP", "FTNT", "ANET", "MRVL", "ON", "NXPI", "MCHP", "ADI",
        "DELL", "HPQ", "ACN", "SMCI", "ARM", "PLTR", "SNOW", "DDOG", "NET", "ZS",
        "MDB", "OKTA", "TTD", "UBER", "ABNB", "DASH", "SHOP", "XYZ", "COIN", "HOOD",
        "APP", "PINS", "SNAP", "SPOT", "TWLO", "TSM", "MSTR", "GDDY", "FICO", "CDW",
    ],
    "Financials": [
        "JPM", "BAC", "WFC", "C", "GS", "MS", "BLK", "SCHW", "AXP", "V",
        "MA", "PYPL", "SPGI", "MCO", "ICE", "CME", "AON", "TRV", "PGR",
        "ALL", "MET", "PRU", "AIG", "BRK-B", "USB", "PNC", "TFC", "COF", "BK",
        "STT", "NTRS", "FITB", "KEY", "RF", "HBAN", "CFG", "MTB", "AMP", "TROW",
        "BEN", "IVZ", "NDAQ", "CBOE", "MSCI", "FIS", "CB", "AFL", "HIG", "CINF",
        "WRB", "KKR", "BX", "APO", "ARES", "RJF", "SYF", "ALLY", "L", "AJG",
    ],
    "Healthcare": [
        "UNH", "JNJ", "LLY", "PFE", "ABBV", "TMO", "ABT", "DHR", "MRK", "BMY",
        "AMGN", "GILD", "CVS", "CI", "HUM", "ELV", "ISRG", "SYK", "BSX", "MDT",
        "ZTS", "REGN", "VRTX", "BIIB", "ILMN", "EW", "DXCM", "IDXX", "A", "IQV",
        "MTD", "WAT", "BDX", "BAX", "ZBH", "RMD", "HCA", "MCK", "COR", "CAH",
        "MRNA", "ALNY", "INCY", "STE", "PODD", "GEHC", "VEEV", "ALGN", "WST", "LH",
        "DGX", "UHS", "TECH", "CRL", "RVTY", "BNTX", "NVO", "NVS", "AZN", "GSK",
    ],
    "Consumer": [
        "WMT", "COST", "HD", "LOW", "TGT", "NKE", "SBUX", "MCD", "CMG", "YUM",
        "KO", "PEP", "PG", "CL", "KMB", "GIS", "CPB", "HSY", "MDLZ",
        "EBAY", "ETSY", "ROST", "TJX", "DG", "DLTR", "F", "GM", "RIVN",
        "BKNG", "MAR", "HLT", "LVS", "WYNN", "MGM", "DIS", "CMCSA", "CHTR", "WBD",
        "LULU", "DECK", "ULTA", "BBY", "ORLY", "AZO", "TSCO", "KR", "SYY", "MNST",
        "KDP", "STZ", "TAP", "MO", "PM", "CLX", "CHD", "EL", "TSN", "HRL",
        "SJM", "KHC", "ADM", "DPZ", "DRI", "LEN", "DHI", "PHM", "NVR", "EXPE",
        "RCL", "CCL", "NCLH", "DAL", "UAL", "LUV", "AAL", "CVNA", "W", "WSM",
    ],
    "Industrials_Energy": [
        "BA", "CAT", "DE", "HON", "UNP", "UPS", "RTX", "LMT", "GE", "MMM",
        "XOM", "CVX", "COP", "SLB", "HAL", "EOG", "MPC", "VLO", "PSX", "OXY",
        "LIN", "APD", "ECL", "SHW", "DD", "DOW", "NEM", "FCX", "NUE", "VMC",
        "ETN", "EMR", "ITW", "PH", "CMI", "PCAR", "FDX", "CSX", "NSC", "WM",
        "RSG", "NOC", "GD", "LHX", "TDG", "JCI", "CARR", "OTIS", "TT", "GWW",
        "FAST", "ODFL", "URI", "KMI", "WMB", "OKE", "BKR", "DVN", "FANG", "CTRA",
        "APA", "ALB", "MLM", "PPG", "CTVA", "MOS", "CF", "STLD", "AA", "MP",
    ],
    "Defensive_Yield": [
        "AMT", "PLD", "CCI", "EQIX", "PSA", "SPG", "O", "WELL", "DLR", "AVB",
        "NEE", "DUK", "SO", "D", "AEP", "EXC", "SRE", "XEL", "T", "VZ",
        "TMUS", "ED", "PEG", "WEC", "ES", "ETR", "AWK", "PCG", "EIX", "ARE",
        "VICI", "IRM", "EXR", "MAA", "EQR", "INVH", "SBAC", "CBRE", "KIM", "REG",
    ],
    "Macro_ETFs": [
        "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "GLD", "SLV", "USO", "UNG",
        "TLT", "IEF", "HYG", "LQD", "VIXY",
        "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB", "XLRE", "XLC",
        "EFA", "EEM", "VWO", "VEA", "AGG", "BND", "TIP", "SHY", "EMB", "JNK",
        "GDX", "XBI", "SMH", "SOXX", "ARKK", "VNQ", "UUP", "FXI", "EWJ", "EWG",
        "EWZ", "INDA", "KWEB", "DBC", "IBIT",
    ],
    "Macro_Indices_Context": [
        "^GSPC", "^IXIC", "^DJI", "^RUT", "^VIX", "^TNX", "^FVX", "^IRX",
        "DX-Y.NYB", "EURUSD=X", "JPY=X", "GC=F", "CL=F", "BTC-USD", "ETH-USD",
    ],
    "International": [
        "SHEL.L", "AZN.L", "BP.L", "UL.L", "HSBA.L", "ULVR.L", "GSK.L", "DGE.L", "RIO.L", "GLEN.L",
        "LSEG.L", "BARC.L", "LLOY.L", "NG.L", "VOD.L", "REL.L", "BATS.L", "RR.L",
        "SAP.DE", "SIE.DE", "ALV.DE", "BAS.DE", "BMW.DE", "MBG.DE", "VOW3.DE", "DTE.DE", "DBK.DE", "ADS.DE",
        "IFX.DE", "MUV2.DE", "BAYN.DE", "RHM.DE",
        "ASML.AS", "INGA.AS", "PHIA.AS", "ADYEN.AS", "HEIA.AS",
        "MC.PA", "OR.PA", "AIR.PA", "TTE.PA", "SU.PA", "BNP.PA", "AI.PA", "SAF.PA", "RMS.PA", "KER.PA", "CS.PA",
        "SAN.MC", "IBE.MC", "ITX.MC", "BBVA.MC", "TEF.MC",
        "ENEL.MI", "ENI.MI", "ISP.MI", "UCG.MI", "RACE.MI",
        "NESN.SW", "ROG.SW", "NOVN.SW", "UBSG.SW", "ZURN.SW",
        "NOVO-B.CO", "NVO.CO", "ERIC-B.ST", "VOLV-B.ST", "EQNR.OL",
        "7203.T", "9984.T", "6758.T", "6861.T", "8306.T", "9432.T", "6098.T", "7974.T", "8035.T", "4063.T",
        "0700.HK", "9988.HK", "1299.HK", "0005.HK", "3690.HK", "1810.HK",
        "BHP.AX", "CBA.AX", "WES.AX", "CSL.AX", "NAB.AX", "WBC.AX", "ANZ.AX", "FMG.AX", "MQG.AX", "WOW.AX",
        "RY.TO", "TD.TO", "ENB.TO", "CNR.TO", "SHOP.TO", "BNS.TO", "BMO.TO", "CNQ.TO", "SU.TO", "TRP.TO", "CP.TO", "ATD.TO",
        "BABA", "PDD", "JD", "BIDU", "NIO", "MELI", "VALE", "PBR", "SE", "INFY", "HDB", "IBN", "TM", "SONY",
    ],
}

# Flatten the dictionary into a single list
TICKERS = [ticker for category, tickers in TICKER_UNIVERSE.items() for ticker in tickers]

# ==============================================================================
# 3. DOWNLOAD & CLEANING LOGIC
# ==============================================================================

def download_and_cache_data():
    print("=" * 80)
    print(" REAL MARKET DATA DOWNLOADER")
    print("=" * 80)
    print(f"Target Tickers : {len(TICKERS)}")
    print(f"Date Range     : {START_DATE} to {END_DATE}")
    print(f"Cache Directory: {CACHE_DIR.resolve()}")
    print("-" * 80)

    print("Fetching data from Yahoo Finance (this may take 1-2 minutes)...")
    
    try:
        raw_data = yf.download(
            TICKERS, 
            start=START_DATE, 
            end=END_DATE, 
            group_by='ticker', 
            auto_adjust=True,  
            threads=True,      
            progress=False     
        )
    except Exception as e:
        print(f"[CRITICAL ERROR] Failed to download data: {e}")
        return

    if raw_data is None:
        print("[CRITICAL ERROR] yfinance returned None.")
        return
        
    raw_df = cast(pd.DataFrame, raw_data)
    if raw_df.empty:
        print("[CRITICAL ERROR] yfinance returned empty DataFrame.")
        return

    successful_tickers = 0
    skipped_tickers = 0
    min_required_days = 800  # Ensure enough data for 300-day warmup + training

    print("Cleaning and caching data...")
    
    for ticker in TICKERS:
        try:
            # Extract data for the specific ticker
            if len(TICKERS) == 1:
                df = raw_df.copy()
            else:
                extracted = raw_df[ticker]
                if isinstance(extracted, pd.Series):
                    df = extracted.to_frame()
                else:
                    df = cast(pd.DataFrame, extracted).copy()
            
            # Ensure we have the required columns
            required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_cols = [c for c in required_cols if c not in df.columns]
            if missing_cols:
                print(f"  [SKIP] {ticker:<8} | Missing columns: {missing_cols}")
                skipped_tickers += 1
                continue

            df = df[required_cols].copy()
            df = df.dropna(subset=['Close', 'Volume'])
            df = df[df['Volume'] > 0]
            
            if len(df) < min_required_days:
                print(f"  [SKIP] {ticker:<8} | Insufficient data ({len(df)} days < {min_required_days})")
                skipped_tickers += 1
                continue

            df = df.sort_index()

            # ==================================================================
            # FIX: ACTUALLY SAVE THE FILE TO DISK
            # ==================================================================
            # Replace dots in international tickers (e.g., SAP.DE -> SAP_DE) for safe filenames
            safe_ticker_name = ticker.replace('.', '_')
            csv_path = CACHE_DIR / f"{safe_ticker_name}.csv"
            
            # Save to CSV
            df.to_csv(csv_path)
            
            successful_tickers += 1
            print(f"  [OK]   {ticker:<8} | {len(df):>4} days | Saved to {csv_path.name}")

        except Exception as e:
            print(f"  [ERROR] {ticker:<8} | Could not save file: {e}")
            skipped_tickers += 1

    print("-" * 80)
    print(" DOWNLOAD COMPLETE")
    print(f"Successfully cached : {successful_tickers} tickers")
    print(f"Skipped/Failed      : {skipped_tickers} tickers")
    
    # Calculate total size
    total_size = sum(f.stat().st_size for f in CACHE_DIR.glob('*.csv'))
    print(f"Total size on disk  : ~{total_size / 1024 / 1024:.2f} MB")

if __name__ == "__main__":
    try:
        import yfinance
    except ImportError:
        print("ERROR: yfinance is not installed. Please run: pip install yfinance")
        exit(1)
        
    download_and_cache_data()