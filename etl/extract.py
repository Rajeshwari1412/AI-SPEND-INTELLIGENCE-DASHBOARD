"""
AICostIQ ETL Extract Module.

Supports reading CSV and Excel (.xlsx / .xls) files from disk or uploaded
file-like streams, validating file extensions and non-empty payloads.
"""

from __future__ import annotations

from pathlib import Path
from typing import IO, Union

import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


class ExtractError(ValueError):
    """Raised when an input file cannot be parsed or has an unsupported format."""


def extract_dataset(source: Union[Path, str, IO[bytes]], filename: str | None = None) -> pd.DataFrame:
    """
    Extract raw AI API usage records from a CSV or Excel file.

    Args:
        source: Local file path or uploaded binary file-like object.
        filename: Optional original filename (used for extension check on streams).

    Returns:
        Raw pandas DataFrame.

    Raises:
        ExtractError: If file does not exist, format is unsupported, or file is empty/corrupt.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ExtractError(f"File not found: {path}")
        ext = path.suffix.lower()
        target: Union[Path, IO[bytes]] = path
        label = path.name
    else:
        if not filename:
            raise ExtractError("Filename must be provided when extracting from an uploaded stream.")
        ext = Path(filename).suffix.lower()
        target = source
        label = filename

    if ext not in SUPPORTED_EXTENSIONS:
        raise ExtractError(
            f"Unsupported file format '{ext}' for '{label}'. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        )

    try:
        if ext == ".csv":
            df = pd.read_csv(target)
        else:
            df = pd.read_excel(target, engine="openpyxl" if ext == ".xlsx" else None)
    except Exception as exc:
        raise ExtractError(f"Failed to read '{label}': {exc}") from exc

    if df.empty:
        raise ExtractError(f"The file '{label}' contains 0 rows.")

    # Normalize column whitespace
    df.columns = [str(c).strip() for c in df.columns]
    return df
