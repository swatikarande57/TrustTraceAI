"""Data acquisition, validation, splitting, and preprocessing modules."""

from src.data_processing.acquisition import (
    DEFAULT_DATASET_REF,
    DEFAULT_RAW_CSV_PATH,
    KaggleCredentialsError,
    download_kaggle_dataset,
)
from src.data_processing.preprocessing import (
    CANONICAL_FEATURE_COLUMNS,
    DEFAULT_PREPROCESSOR_PATH,
    DEFAULT_PROCESSED_DIR,
    build_base_preprocessor,
    remove_exact_duplicates,
    run_preprocessing_pipeline,
    stratified_train_test_split,
)
from src.data_processing.validation import (
    EXPECTED_COLUMNS,
    DatasetValidationError,
    run_dataset_validation,
    validate_credit_card_dataframe,
)

__all__ = [
    "CANONICAL_FEATURE_COLUMNS",
    "DEFAULT_DATASET_REF",
    "DEFAULT_PREPROCESSOR_PATH",
    "DEFAULT_PROCESSED_DIR",
    "DEFAULT_RAW_CSV_PATH",
    "DatasetValidationError",
    "EXPECTED_COLUMNS",
    "KaggleCredentialsError",
    "build_base_preprocessor",
    "download_kaggle_dataset",
    "remove_exact_duplicates",
    "run_dataset_validation",
    "run_preprocessing_pipeline",
    "stratified_train_test_split",
    "validate_credit_card_dataframe",
]
