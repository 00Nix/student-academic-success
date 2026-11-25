from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_PATH = DATA_DIR / "student_dropout.csv"

def load_dataset() -> pd.DataFrame:
    """Loads the dataset from data/ if available; otherwise fetches from UCI and saves it."""
    if CSV_PATH.exists():
        return pd.read_csv(CSV_PATH)
    
    dataset = fetch_ucirepo(id=697)
    df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False)
    return df

if __name__ == "__main__":
    df = load_dataset()
    print(f"Saved dataset to {CSV_PATH}")
    print(f"Dataset shape: {df.shape}")
    print("\nTarget distribution:")
    print(df["Target"].value_counts())
