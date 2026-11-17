"""Ingestion metadata for the Online Retail II workbook.

This module provides a machine-readable description of an ingestion run,
including source-file hash, worksheet-level row counts, timestamps and
runtime versions.  Metadata is intentionally decoupled from the loaded
DataFrame so it can be serialised to disk independently.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def compute_file_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    """Compute the SHA-256 hex digest of a file.

    The file is read in chunks so that very large workbooks do not need to
    be loaded entirely into memory.

    Args:
        file_path: Path to the file to hash.
        chunk_size: Number of bytes to read per iteration.

    Returns:
        Lower-case SHA-256 hex digest.
    """
    file_path = Path(file_path)
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class IngestionMetadata:
    """Machine-readable metadata describing a single ingestion run.

    Attributes:
        source_file: Basename of the ingested workbook.
        source_file_sha256: SHA-256 of the ingested workbook (immutable
            identifier for reproducibility).
        sheets: Per-worksheet records with row/column counts and schema
            validation notes.
        total_rows: Number of rows in the combined DataFrame.
        total_columns: Number of columns in the combined DataFrame.
        combined: Whether multiple worksheets were concatenated.
    """

    def __init__(
        self,
        source_file: str,
        source_file_sha256: str,
        sheets: List[Dict[str, Any]],
        total_rows: int,
        total_columns: int,
        combined: bool = True,
    ) -> None:
        self.source_file = source_file
        self.source_file_sha256 = source_file_sha256
        self.sheets = sheets
        self.total_rows = total_rows
        self.total_columns = total_columns
        self.combined = combined
        self.ingestion_timestamp = datetime.now(timezone.utc)
        self.python_version = sys.version
        self.pandas_version = pd.__version__
        self.platform = platform.platform()

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable dictionary representation."""
        return {
            "source_file": self.source_file,
            "source_file_sha256": self.source_file_sha256,
            "ingestion_timestamp_utc": self.ingestion_timestamp.isoformat(),
            "python_version": self.python_version,
            "pandas_version": self.pandas_version,
            "platform": self.platform,
            "combined": self.combined,
            "total_rows": self.total_rows,
            "total_columns": self.total_columns,
            "sheets": self.sheets,
        }

    def to_json(self, path: Path) -> None:
        """Write the metadata to ``path`` as pretty-printed JSON.

        Parent directories are created if they do not exist.

        Args:
            path: Destination file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, default=str)

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"IngestionMetadata(source_file={self.source_file!r}, "
            f"total_rows={self.total_rows}, total_columns={self.total_columns})"
        )