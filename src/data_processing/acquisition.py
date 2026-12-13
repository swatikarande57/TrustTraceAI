"""Kaggle API dataset acquisition utility for TrustTraceAI."""

from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path

import requests
from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_REF = "mlg-ulb/creditcardfraud"
DEFAULT_RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
DEFAULT_RAW_CSV_PATH = DEFAULT_RAW_DIR / "creditcard.csv"
KAGGLE_API_BASE = "https://www.kaggle.com/api/v1/datasets/download"


class KaggleCredentialsError(RuntimeError):
    """Raised when Kaggle API authentication credentials are missing or invalid."""


class DatasetDownloadError(RuntimeError):
    """Raised when downloading or extracting the Kaggle dataset fails."""


def _load_kaggle_auth() -> tuple[tuple[str, str] | None, dict[str, str]]:
    """Resolve Kaggle API credentials from env vars, local .env, or ~/.kaggle/kaggle.json."""
    env_candidates: dict[str, str] = {}
    for env_path in (PROJECT_ROOT / ".env", PROJECT_ROOT / "backend" / ".env"):
        if env_path.is_file():
            for key, val in dotenv_values(env_path).items():
                if val:
                    env_candidates[key] = val

    api_token = os.environ.get("KAGGLE_API_TOKEN") or env_candidates.get("KAGGLE_API_TOKEN")
    if api_token:
        return None, {"Authorization": f"Bearer {api_token.strip()}"}

    username = os.environ.get("KAGGLE_USERNAME") or env_candidates.get("KAGGLE_USERNAME")
    key = os.environ.get("KAGGLE_KEY") or env_candidates.get("KAGGLE_KEY")
    if username and key:
        return (username.strip(), key.strip()), {}

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.is_file():
        try:
            payload = json.loads(kaggle_json.read_text(encoding="utf-8"))
        except Exception as exc:
            raise KaggleCredentialsError(
                f"Failed to parse Kaggle credentials file at '{kaggle_json}'."
            ) from exc

        token_val = payload.get("token")
        if token_val:
            return None, {"Authorization": f"Bearer {str(token_val).strip()}"}

        user_val = payload.get("username")
        key_val = payload.get("key")
        if user_val and key_val:
            return (str(user_val).strip(), str(key_val).strip()), {}

    raise KaggleCredentialsError(
        "Kaggle API credentials not found. Place 'kaggle.json' at "
        f"'{kaggle_json}', or set KAGGLE_USERNAME and KAGGLE_KEY (or KAGGLE_API_TOKEN)."
    )


def download_kaggle_dataset(
    dataset_ref: str = DEFAULT_DATASET_REF,
    output_dir: Path = DEFAULT_RAW_DIR,
    force: bool = False,
) -> Path:
    """Download and extract creditcard.csv from Kaggle into datasets/raw/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target_csv = output_dir / "creditcard.csv"
    if target_csv.is_file() and not force:
        return target_csv

    basic_auth, headers = _load_kaggle_auth()
    download_url = f"{KAGGLE_API_BASE}/{dataset_ref}"
    zip_path = output_dir / "creditcardfraud.zip"

    try:
        with requests.get(
            download_url,
            auth=basic_auth,
            headers=headers,
            stream=True,
            timeout=120,
        ) as resp:
            if resp.status_code in (401, 403):
                raise KaggleCredentialsError(
                    f"Kaggle API rejected credentials with HTTP {resp.status_code}. "
                    "Verify your Kaggle username/key or API token and dataset terms acceptance."
                )
            if resp.status_code != 200:
                raise DatasetDownloadError(
                    f"Kaggle API download failed with HTTP {resp.status_code}."
                )

            with zip_path.open("wb") as handle:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
    except (KaggleCredentialsError, DatasetDownloadError):
        if zip_path.exists():
            zip_path.unlink()
        raise
    except requests.RequestException as exc:
        if zip_path.exists():
            zip_path.unlink()
        raise DatasetDownloadError(
            f"Network error downloading Kaggle dataset: {type(exc).__name__}"
        ) from exc

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
            if not csv_members:
                raise DatasetDownloadError("Downloaded Kaggle archive contains no CSV file.")
            chosen = next(
                (m for m in csv_members if Path(m).name.lower() == "creditcard.csv"),
                csv_members[0],
            )
            with zf.open(chosen) as src_file, target_csv.open("wb") as dst_file:
                shutil.copyfileobj(src_file, dst_file)
    except zipfile.BadZipFile as exc:
        raise DatasetDownloadError(
            "Downloaded response was not a valid ZIP archive (check Kaggle credentials)."
        ) from exc
    finally:
        if zip_path.exists():
            zip_path.unlink()

    if not target_csv.is_file() or target_csv.stat().st_size == 0:
        raise DatasetDownloadError("Extracted creditcard.csv is missing or empty.")

    return target_csv


if __name__ == "__main__":
    csv_file = download_kaggle_dataset()
    print(f"Dataset ready at: {csv_file}")
