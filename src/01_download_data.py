"""Day 1 - download application_train.csv from the Kaggle Home Credit competition.

Before running:
  1. Join the competition and accept the rules:
     https://www.kaggle.com/competitions/home-credit-default-risk
  2. Put your Kaggle API token at  C:\\Users\\<you>\\.kaggle\\kaggle.json
     (never commit this file).
"""
import sys
import zipfile

from config import RAW_DIR, RAW_FILE

COMPETITION = "home-credit-default-risk"
FILE_NAME = "application_train.csv"


def main() -> None:
    if RAW_FILE.exists():
        print(f"Already downloaded: {RAW_FILE}")
        return
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit("Install the Kaggle client first:  pip install kaggle")

    api = KaggleApi()
    api.authenticate()
    print(f"Downloading {FILE_NAME} ...")
    api.competition_download_file(COMPETITION, FILE_NAME, path=str(RAW_DIR), quiet=False)

    zipped = RAW_DIR / f"{FILE_NAME}.zip"
    if zipped.exists():
        with zipfile.ZipFile(zipped) as zf:
            zf.extractall(RAW_DIR)
        zipped.unlink()
    print(f"Saved to {RAW_FILE}")


if __name__ == "__main__":
    main()
