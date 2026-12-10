import os
import yfinance as yf
import pandas as pd
import numpy as np

def fetch_and_prep_spx(
        ticker: str = "^GSPC",
        start_date: str = "2005-01-01",
        end_date: str = "2026-01-01",
        split_date: str = "2024-01-01",
        output_dir: str = "data"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download S&P500 data, then compute log-returns and perform train/test split.

    Args:
        ticker (str, optional): financial product ticker. Defaults to "^GSPC".
        start_date (str, optional): Defaults to "2005-01-01".
        end_date (str, optional): . Defaults to "2026_01_01".
        split_date (str, optional): starting Test split date. Defaults to "2024_01_01".
        output_dir (str, optional): where to save data. Defaults to "data".

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: _description_
    """
    os.makedirs(output_dir, exist_ok=True)

    # Download data
    raw = yf.download(
        ticker, 
        start=start_date,
        end=end_date,
        multi_level_index=False,
        progress=False
    )

    df = raw[["Close"]].rename(columns={"Close" : "close"}).dropna() # rename col 
    df.index.name = "date" #set index

    # Compute daily log-returns log(S_{t}/S_{t-1})*100
    df["log_returns"] = np.log(df["close"]).diff()

    # Compute simple returns (in terms of % variation)
    df["returns"] = df["close"].pct_change(periods=1)

    df = df.dropna()

    # Train/Test split
    train_df = df.loc[df.index < split_date].copy()
    test_df = df.loc[df.index >= split_date].copy()

    # Data Paths
    train_path = os.path.join(output_dir, "sp500_train.csv")
    test_path = os.path.join(output_dir, "sp500_test.csv")

    # Create CSVs
    train_df.to_csv(train_path)
    test_df.to_csv(test_path)

    print(f"Saved Train: {len(train_df)} obs ({train_df.index.min().date()} -> {train_df.index.max().date()})")
    print(f"Saved Test:  {len(test_df)} obs ({test_df.index.min().date()} -> {test_df.index.max().date()})")
    print(f"Train Excess Kurtosis: {train_df['returns'].kurt():.2f} (Gaussian = 0.00)")

    return train_df, test_df


if __name__ == "__main__":
    fetch_and_prep_spx()