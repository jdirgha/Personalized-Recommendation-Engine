"""
I/O utilities for reading/writing data in various formats.

Supports CSV, Parquet, NPZ, and JSON formats with consistent error handling.
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def read_csv(path: str, **kwargs) -> pd.DataFrame:
    """
    Read CSV file into pandas DataFrame.

    Parameters
    ----------
    path : str
        Path to CSV file.
    **kwargs
        Additional arguments passed to pd.read_csv.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.

    Raises
    ------
    FileNotFoundError
        If file does not exist.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    return pd.read_csv(path, **kwargs)


def write_csv(df: pd.DataFrame, path: str, **kwargs) -> None:
    """
    Write pandas DataFrame to CSV file.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to write.
    path : str
        Output path for CSV file.
    **kwargs
        Additional arguments passed to df.to_csv.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(path, **kwargs)


def read_parquet(path: str, **kwargs) -> pd.DataFrame:
    """
    Read Parquet file into pandas DataFrame.

    Parameters
    ----------
    path : str
        Path to Parquet file.
    **kwargs
        Additional arguments passed to pd.read_parquet.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.

    Raises
    ------
    FileNotFoundError
        If file does not exist.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {path}")

    return pd.read_parquet(path, **kwargs)


def write_parquet(df: pd.DataFrame, path: str, **kwargs) -> None:
    """
    Write pandas DataFrame to Parquet file.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to write.
    path : str
        Output path for Parquet file.
    **kwargs
        Additional arguments passed to df.to_parquet.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(path, **kwargs)


def load_npz(path: str) -> Dict[str, np.ndarray]:
    """
    Load NPZ file into dictionary of arrays.

    Parameters
    ----------
    path : str
        Path to NPZ file.

    Returns
    -------
    dict
        Dictionary mapping keys to numpy arrays.

    Raises
    ------
    FileNotFoundError
        If file does not exist.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"NPZ file not found: {path}")

    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.keys()}


def save_npz(path: str, **arrays) -> None:
    """
    Save arrays to NPZ file.

    Parameters
    ----------
    path : str
        Output path for NPZ file.
    **arrays
        Named arrays to save.

    Examples
    --------
    >>> save_npz("embeddings.npz", item_ids=ids, embeddings=emb)
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez(path, **arrays)


def load_json(path: str) -> Any:
    """
    Load JSON file.

    Parameters
    ----------
    path : str
        Path to JSON file.

    Returns
    -------
    Any
        Loaded JSON data (dict, list, etc.).

    Raises
    ------
    FileNotFoundError
        If file does not exist.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with open(path, "r") as f:
        return json.load(f)


def save_json(data: Any, path: str, indent: int = 2) -> None:
    """
    Save data to JSON file.

    Parameters
    ----------
    data : Any
        Data to save (must be JSON-serializable).
    path : str
        Output path for JSON file.
    indent : int
        Indentation level for pretty printing.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        json.dump(data, f, indent=indent)


def ensure_dir(path: str) -> Path:
    """
    Ensure directory exists, creating it if necessary.

    Parameters
    ----------
    path : str
        Directory path.

    Returns
    -------
    Path
        Path object for the directory.
    """
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def file_exists(path: str) -> bool:
    """
    Check if file exists.

    Parameters
    ----------
    path : str
        File path to check.

    Returns
    -------
    bool
        True if file exists, False otherwise.
    """
    return Path(path).exists()

