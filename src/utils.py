
"""Shared utility functions for the retail sales analysis project."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List
import hashlib


@dataclass
class IngestionMetadata:
    """Stores metadata about an Excel ingestion operation."""

    file_path: str
    file_name: str
    file_size_bytes: int
    file_hash: str
    sheets_loaded: List[str]
    total_rows: int
    total_columns: int
    schema_issues: Dict[str, Dict[str, List[str]]]

    @property
    def source_file(self) -> str:
        """Return the original workbook filename."""
        return self.file_name


    @property
    def source_file_sha256(self) -> str:
        """Return the SHA-256 checksum of the source workbook."""
        return self.file_hash


    
    @property
    def combined(self) -> bool:
        """Indicate whether multiple worksheets were combined."""
        return len(self.sheets_loaded) > 1

    @property
    def sheets(self) -> List[Dict[str, Any]]:
        """Return schema information for each loaded worksheet."""



        result = []

        for sheet_name in self.sheets_loaded:
            issues = self.schema_issues.get(sheet_name, {})

            result.append({
                "sheet_name": sheet_name,
                "missing_expected_columns": issues.get(
                    "missing_columns", []
                ),
                "unexpected_columns": issues.get(
                    "unexpected_columns", []
                ),
            })

        return result

    @property
    def file_size(self) -> int:
        """Return the workbook size in bytes."""
        return self.file_size_bytes

    def to_dict(self) -> Dict[str, Any]:
        """Return metadata as a JSON-compatible dictionary."""

        result = asdict(self)

        # Include compatibility properties in the exported metadata.
        result["source_file"] = self.source_file
        result["source_file_sha256"] = self.source_file_sha256
        result["combined"] = self.combined
        result["sheets"] = self.sheets
        result["file_size"] = self.file_size

        return result


def compute_file_sha256(file_path: str | Path) -> str:
    """Calculate the SHA-256 checksum of a file."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"File not found: {path}"
        )

    sha256_hash = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            sha256_hash.update(chunk)

    return sha256_hash.hexdigest()
