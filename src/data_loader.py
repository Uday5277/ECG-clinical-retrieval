import os
import ast
import wfdb
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from src.config import (
    CSV_PATH, SCP_PATH, RECORDS_DIR,
    SAMPLING_RATE, TRAIN_FOLDS, VAL_FOLD, TEST_FOLD
)


def load_metadata():
    """Load and return the full PTB-XL metadata CSV as a DataFrame."""
    df = pd.read_csv(CSV_PATH, index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
    return df


def load_scp_statements():
    """Load the SCP statements lookup table."""
    return pd.read_csv(SCP_PATH, index_col=0)


def load_ecg_signal(filename_lr):
    """
    Load a single ECG waveform from disk.
    Returns numpy array of shape (1000, 12).
    filename_lr is the relative path stored in the CSV.
    """
    # Build full path — strip extension because wfdb adds it
    path = os.path.join(os.path.dirname(CSV_PATH), filename_lr)
    record = wfdb.rdrecord(path)
    signal = record.p_signal          # shape: (1000, 12)
    signal = signal.astype(np.float32)

    # Replace NaN values with 0
    signal = np.nan_to_num(signal)
    return signal


def get_diagnostic_superclass(scp_codes, scp_df):
    """
    Map raw scp_codes dict to diagnostic superclass labels.
    Returns a list of superclass strings e.g. ['NORM'] or ['MI', 'HYP']
    """
    superclasses = []
    for code, likelihood in scp_codes.items():
        if code in scp_df.index:
            sc = scp_df.loc[code, "diagnostic_class"]
            if pd.notna(sc) and sc not in superclasses:
                superclasses.append(sc)
    return superclasses


def split_dataframe(df):
    """Split the dataframe into train, val, test using PTB-XL recommended folds."""
    train_df = df[df["strat_fold"].isin(TRAIN_FOLDS)].copy()
    val_df   = df[df["strat_fold"] == VAL_FOLD].copy()
    test_df  = df[df["strat_fold"] == TEST_FOLD].copy()
    return train_df, val_df, test_df


class PTBXLDataset(Dataset):
    """
    PyTorch Dataset for PTB-XL.
    Each item returns:
      - signal: numpy array (1000, 12)
      - report: string — the clinical text
      - scp_codes: dict — raw diagnosis codes
      - ecg_id: int
    """

    def __init__(self, dataframe, scp_df):
        self.df     = dataframe.reset_index()
        self.scp_df = scp_df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row     = self.df.iloc[idx]
        signal  = load_ecg_signal(row["filename_lr"])
        report  = str(row["report"]) if pd.notna(row["report"]) else ""
        scp     = row["scp_codes"]
        ecg_id  = int(row["ecg_id"])

        return {
            "signal"    : signal,
            "report"    : report,
            "scp_codes" : scp,
            "ecg_id"    : ecg_id,
        }


if __name__ == "__main__":
    print("Loading metadata...")
    df     = load_metadata()
    scp_df = load_scp_statements()

    print(f"Total records : {len(df)}")
    print(f"Columns       : {list(df.columns)}")
    print(f"\nSample report :\n{df['report'].iloc[0]}")
    print(f"\nSample scp_codes: {df['scp_codes'].iloc[0]}")

    train_df, val_df, test_df = split_dataframe(df)
    print(f"\nTrain: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # Test loading one ECG signal
    sample_row = df.iloc[0]
    signal = load_ecg_signal(sample_row["filename_lr"])
    print(f"\nECG signal shape: {signal.shape}")   # should print (1000, 12)
    print(f"Signal dtype    : {signal.dtype}")
    print(f"Signal min/max  : {signal.min():.4f} / {signal.max():.4f}")

    # Test dataset
    dataset = PTBXLDataset(train_df, scp_df)
    sample  = dataset[0]
    print(f"\nDataset sample keys : {list(sample.keys())}")
    print(f"Signal shape        : {sample['signal'].shape}")
    print(f"Report preview      : {sample['report'][:80]}...")
    print("\nData loader working correctly!")