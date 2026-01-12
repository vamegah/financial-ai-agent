"""
File handling utilities for TRACE system.
"""

import json
import yaml
import csv
import pickle
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple, Union
import logging
from pathlib import Path
import gzip
import zipfile
import io
from datetime import datetime
import os

logger = logging.getLogger(__name__)


class JSONHandler:
    """Handler for JSON files"""

    @staticmethod
    def load(filepath: Union[str, Path]) -> Any:
        """Load JSON file"""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error in {filepath}: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Failed to load JSON from {filepath}: {str(e)}")
            raise

    @staticmethod
    def save(data: Any, filepath: Union[str, Path], indent: int = 2) -> None:
        """Save data to JSON file"""
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=indent, default=str)
            logger.debug(f"Saved JSON to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save JSON to {filepath}: {str(e)}")
            raise

    @staticmethod
    def save_pretty(data: Any, filepath: Union[str, Path]) -> None:
        """Save JSON with pretty formatting"""
        JSONHandler.save(data, filepath, indent=4)

    @staticmethod
    def validate_json(content: str) -> bool:
        """Validate JSON string"""
        try:
            json.loads(content)
            return True
        except json.JSONDecodeError:
            return False


class YAMLHandler:
    """Handler for YAML files"""

    @staticmethod
    def load(filepath: Union[str, Path]) -> Any:
        """Load YAML file"""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except yaml.YAMLError as e:
            logger.error(f"YAML parse error in {filepath}: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Failed to load YAML from {filepath}: {str(e)}")
            raise

    @staticmethod
    def save(data: Any, filepath: Union[str, Path]) -> None:
        """Save data to YAML file"""
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                yaml.dump(data, f, default_flow_style=False)
            logger.debug(f"Saved YAML to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save YAML to {filepath}: {str(e)}")
            raise

    @staticmethod
    def merge_yaml_files(filepaths: List[Union[str, Path]]) -> Dict[str, Any]:
        """Merge multiple YAML files"""
        merged_data = {}

        for filepath in filepaths:
            data = YAMLHandler.load(filepath)
            merged_data.update(data)

        return merged_data


class CSVHandler:
    """Handler for CSV files"""

    @staticmethod
    def load(
        filepath: Union[str, Path], delimiter: str = ",", encoding: str = "utf-8"
    ) -> List[Dict[str, Any]]:
        """Load CSV file as list of dictionaries"""
        try:
            with open(filepath, "r", encoding=encoding) as f:
                reader = csv.DictReader(f, delimiter=delimiter)
                return list(reader)
        except Exception as e:
            logger.error(f"Failed to load CSV from {filepath}: {str(e)}")
            raise

    @staticmethod
    def save(
        data: List[Dict[str, Any]],
        filepath: Union[str, Path],
        fieldnames: Optional[List[str]] = None,
        delimiter: str = ",",
        encoding: str = "utf-8",
    ) -> None:
        """Save list of dictionaries to CSV"""
        try:
            if not fieldnames and data:
                fieldnames = list(data[0].keys())

            with open(filepath, "w", encoding=encoding, newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)
                writer.writeheader()
                writer.writerows(data)

            logger.debug(f"Saved CSV to {filepath} ({len(data)} rows)")
        except Exception as e:
            logger.error(f"Failed to save CSV to {filepath}: {str(e)}")
            raise

    @staticmethod
    def append(
        data: List[Dict[str, Any]],
        filepath: Union[str, Path],
        fieldnames: Optional[List[str]] = None,
        delimiter: str = ",",
        encoding: str = "utf-8",
    ) -> None:
        """Append data to existing CSV file"""
        try:
            file_exists = os.path.exists(filepath)

            with open(filepath, "a", encoding=encoding, newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter=delimiter)

                if not file_exists:
                    writer.writeheader()

                writer.writerows(data)

            logger.debug(f"Appended {len(data)} rows to CSV {filepath}")
        except Exception as e:
            logger.error(f"Failed to append to CSV {filepath}: {str(e)}")
            raise


class DataFrameHandler:
    """Handler for pandas DataFrames"""

    @staticmethod
    def load_csv(filepath: Union[str, Path], **kwargs) -> pd.DataFrame:
        """Load CSV as pandas DataFrame"""
        try:
            df = pd.read_csv(filepath, **kwargs)
            logger.debug(f"Loaded DataFrame from {filepath} ({len(df)} rows)")
            return df
        except Exception as e:
            logger.error(f"Failed to load DataFrame from {filepath}: {str(e)}")
            raise

    @staticmethod
    def save_csv(df: pd.DataFrame, filepath: Union[str, Path], **kwargs) -> None:
        """Save DataFrame to CSV"""
        try:
            df.to_csv(filepath, **kwargs)
            logger.debug(f"Saved DataFrame to {filepath} ({len(df)} rows)")
        except Exception as e:
            logger.error(f"Failed to save DataFrame to {filepath}: {str(e)}")
            raise

    @staticmethod
    def load_excel(
        filepath: Union[str, Path],
        sheet_name: Optional[Union[str, int, List[Union[str, int]]]] = 0,
        **kwargs,
    ) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """Load Excel file as DataFrame(s)"""
        try:
            if isinstance(sheet_name, list) or sheet_name is None:
                dfs = pd.read_excel(filepath, sheet_name=sheet_name, **kwargs)
                logger.debug(f"Loaded {len(dfs)} sheets from Excel {filepath}")
                return dfs
            else:
                df = pd.read_excel(filepath, sheet_name=sheet_name, **kwargs)
                logger.debug(f"Loaded DataFrame from Excel {filepath} ({len(df)} rows)")
                return df
        except Exception as e:
            logger.error(f"Failed to load Excel from {filepath}: {str(e)}")
            raise

    @staticmethod
    def save_excel(
        data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
        filepath: Union[str, Path],
        **kwargs,
    ) -> None:
        """Save DataFrame(s) to Excel"""
        try:
            if isinstance(data, dict):
                with pd.ExcelWriter(filepath, **kwargs) as writer:
                    for sheet_name, df in data.items():
                        df.to_excel(writer, sheet_name=str(sheet_name))
                logger.debug(f"Saved {len(data)} sheets to Excel {filepath}")
            else:
                data.to_excel(filepath, **kwargs)
                logger.debug(f"Saved DataFrame to Excel {filepath} ({len(data)} rows)")
        except Exception as e:
            logger.error(f"Failed to save Excel to {filepath}: {str(e)}")
            raise


class CompressedFileHandler:
    """Handler for compressed files"""

    @staticmethod
    def compress_gzip(data: bytes, filepath: Union[str, Path]) -> None:
        """Compress data using gzip"""
        try:
            with gzip.open(filepath, "wb") as f:
                f.write(data)
            logger.debug(f"Compressed data to gzip {filepath}")
        except Exception as e:
            logger.error(f"Failed to compress to gzip {filepath}: {str(e)}")
            raise

    @staticmethod
    def decompress_gzip(filepath: Union[str, Path]) -> bytes:
        """Decompress gzip file"""
        try:
            with gzip.open(filepath, "rb") as f:
                return f.read()
        except Exception as e:
            logger.error(f"Failed to decompress gzip {filepath}: {str(e)}")
            raise

    @staticmethod
    def create_zip(
        files: List[Union[str, Path]],
        zip_path: Union[str, Path],
        compression: int = zipfile.ZIP_DEFLATED,
    ) -> None:
        """Create zip archive from files"""
        try:
            with zipfile.ZipFile(zip_path, "w", compression) as zipf:
                for file in files:
                    zipf.write(file, arcname=os.path.basename(file))
            logger.debug(f"Created zip archive {zip_path} with {len(files)} files")
        except Exception as e:
            logger.error(f"Failed to create zip {zip_path}: {str(e)}")
            raise

    @staticmethod
    def extract_zip(
        zip_path: Union[str, Path], extract_dir: Union[str, Path]
    ) -> List[str]:
        """Extract zip archive"""
        try:
            os.makedirs(extract_dir, exist_ok=True)

            with zipfile.ZipFile(zip_path, "r") as zipf:
                zipf.extractall(extract_dir)
                extracted_files = zipf.namelist()

            logger.debug(f"Extracted {len(extracted_files)} files from {zip_path}")
            return extracted_files
        except Exception as e:
            logger.error(f"Failed to extract zip {zip_path}: {str(e)}")
            raise


class PickleHandler:
    """Handler for pickle files (use with caution for security)"""

    @staticmethod
    def save(
        data: Any, filepath: Union[str, Path], protocol: int = pickle.HIGHEST_PROTOCOL
    ) -> None:
        """Save data using pickle"""
        try:
            with open(filepath, "wb") as f:
                pickle.dump(data, f, protocol=protocol)
            logger.debug(f"Pickled data to {filepath}")
        except Exception as e:
            logger.error(f"Failed to pickle data to {filepath}: {str(e)}")
            raise

    @staticmethod
    def load(filepath: Union[str, Path]) -> Any:
        """Load data from pickle file"""
        try:
            with open(filepath, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            logger.error(f"Failed to load pickle from {filepath}: {str(e)}")
            raise


class FileManager:
    """Comprehensive file manager"""

    def __init__(self, base_dir: Optional[Union[str, Path]] = None):
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()
        self.json_handler = JSONHandler()
        self.yaml_handler = YAMLHandler()
        self.csv_handler = CSVHandler()
        self.df_handler = DataFrameHandler()
        self.compression_handler = CompressedFileHandler()
        self.pickle_handler = PickleHandler()

        # Create base directory if it doesn't exist
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def get_full_path(self, relative_path: Union[str, Path]) -> Path:
        """Get full path from relative path"""
        return self.base_dir / relative_path

    def ensure_directory(self, directory: Union[str, Path]) -> Path:
        """Ensure directory exists"""
        dir_path = self.get_full_path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)
        return dir_path

    def list_files(
        self, directory: Union[str, Path], pattern: str = "*", recursive: bool = False
    ) -> List[Path]:
        """List files in directory matching pattern"""
        dir_path = self.get_full_path(directory)

        if recursive:
            return list(dir_path.rglob(pattern))
        else:
            return list(dir_path.glob(pattern))

    def read_text_file(self, filepath: Union[str, Path]) -> str:
        """Read text file"""
        full_path = self.get_full_path(filepath)

        try:
            with open(full_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            logger.error(f"Failed to read text file {full_path}: {str(e)}")
            raise

    def write_text_file(
        self, filepath: Union[str, Path], content: str, mode: str = "w"
    ) -> None:
        """Write text file"""
        full_path = self.get_full_path(filepath)

        try:
            # Ensure directory exists
            full_path.parent.mkdir(parents=True, exist_ok=True)

            with open(full_path, mode, encoding="utf-8") as f:
                f.write(content)

            logger.debug(f"Wrote text file {full_path}")
        except Exception as e:
            logger.error(f"Failed to write text file {full_path}: {str(e)}")
            raise

    def copy_file(
        self,
        source: Union[str, Path],
        destination: Union[str, Path],
        overwrite: bool = True,
    ) -> None:
        """Copy file"""
        source_path = self.get_full_path(source)
        dest_path = self.get_full_path(destination)

        if not source_path.exists():
            raise FileNotFoundError(f"Source file not found: {source_path}")

        if dest_path.exists() and not overwrite:
            raise FileExistsError(f"Destination file exists: {dest_path}")

        # Ensure destination directory exists
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        import shutil

        shutil.copy2(source_path, dest_path)
        logger.debug(f"Copied {source_path} to {dest_path}")

    def move_file(
        self,
        source: Union[str, Path],
        destination: Union[str, Path],
        overwrite: bool = True,
    ) -> None:
        """Move file"""
        source_path = self.get_full_path(source)
        dest_path = self.get_full_path(destination)

        if not source_path.exists():
            raise FileNotFoundError(f"Source file not found: {source_path}")

        if dest_path.exists() and not overwrite:
            raise FileExistsError(f"Destination file exists: {dest_path}")

        # Ensure destination directory exists
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        import shutil

        shutil.move(source_path, dest_path)
        logger.debug(f"Moved {source_path} to {dest_path}")

    def delete_file(self, filepath: Union[str, Path]) -> None:
        """Delete file"""
        full_path = self.get_full_path(filepath)

        if full_path.exists():
            full_path.unlink()
            logger.debug(f"Deleted file {full_path}")

    def get_file_info(self, filepath: Union[str, Path]) -> Dict[str, Any]:
        """Get file information"""
        full_path = self.get_full_path(filepath)

        if not full_path.exists():
            raise FileNotFoundError(f"File not found: {full_path}")

        stat = full_path.stat()

        return {
            "filename": full_path.name,
            "path": str(full_path),
            "size_bytes": stat.st_size,
            "size_human": FileManager._human_readable_size(stat.st_size),
            "created": datetime.fromtimestamp(stat.st_ctime).isoformat(),
            "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "accessed": datetime.fromtimestamp(stat.st_atime).isoformat(),
            "is_file": full_path.is_file(),
            "is_dir": full_path.is_dir(),
            "extension": full_path.suffix,
            "parent": str(full_path.parent),
        }

    @staticmethod
    def _human_readable_size(size_bytes: int) -> str:
        """Convert bytes to human readable size"""
        for unit in ["B", "KB", "MB", "GB", "TB"]:
            if size_bytes < 1024.0:
                return f"{size_bytes:.2f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.2f} PB"


class TransactionFileHandler:
    """Specialized handler for transaction files"""

    def __init__(self, data_dir: Union[str, Path] = "data/transactions"):
        self.file_manager = FileManager(data_dir)
        self.archive_dir = self.file_manager.get_full_path("archive")
        self.archive_dir.mkdir(exist_ok=True)

    def save_transaction_batch(
        self, transactions: List[Dict[str, Any]], batch_id: Optional[str] = None
    ) -> str:
        """Save transaction batch to file"""

        if not batch_id:
            batch_id = (
                f"batch_{datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}"
            )

        filename = f"transactions_{batch_id}.json"
        filepath = self.file_manager.get_full_path(filename)

        # Save transactions
        self.file_manager.json_handler.save(transactions, filepath)

        # Create metadata
        metadata = {
            "batch_id": batch_id,
            "transaction_count": len(transactions),
            "created_at": datetime.now(datetime.timezone.utc).isoformat(),
            "file_size": filepath.stat().st_size,
            "checksum": self._calculate_checksum(filepath),
        }

        # Save metadata
        metadata_file = filepath.with_suffix(".meta.json")
        self.file_manager.json_handler.save(metadata, metadata_file)

        logger.info(
            f"Saved transaction batch {batch_id} with {len(transactions)} transactions"
        )

        return batch_id

    def load_transaction_batch(
        self, batch_id: str
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Load transaction batch"""

        filename = f"transactions_{batch_id}.json"
        metadata_file = f"transactions_{batch_id}.meta.json"

        transactions = self.file_manager.json_handler.load(
            self.file_manager.get_full_path(filename)
        )

        metadata = self.file_manager.json_handler.load(
            self.file_manager.get_full_path(metadata_file)
        )

        return transactions, metadata

    def archive_batch(self, batch_id: str) -> None:
        """Archive transaction batch"""

        files = [f"transactions_{batch_id}.json", f"transactions_{batch_id}.meta.json"]

        for filename in files:
            source = self.file_manager.get_full_path(filename)
            if source.exists():
                destination = (
                    self.archive_dir
                    / f"{datetime.now(datetime.timezone.utc).strftime('%Y%m%d')}_{filename}"
                )
                self.file_manager.move_file(source, destination)

        logger.info(f"Archived transaction batch {batch_id}")

    def export_to_csv(
        self, transactions: List[Dict[str, Any]], export_name: Optional[str] = None
    ) -> Path:
        """Export transactions to CSV"""

        if not export_name:
            export_name = f"transactions_export_{datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}"

        csv_file = self.file_manager.get_full_path(f"{export_name}.csv")

        # Convert to CSV
        self.file_manager.csv_handler.save(transactions, csv_file)

        logger.info(f"Exported {len(transactions)} transactions to {csv_file}")

        return csv_file

    def _calculate_checksum(self, filepath: Path) -> str:
        """Calculate file checksum"""
        import hashlib

        hasher = hashlib.sha256()

        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hasher.update(chunk)

        return hasher.hexdigest()


# Convenience functions
def load_json_file(filepath: Union[str, Path]) -> Any:
    """Load JSON file"""
    return JSONHandler.load(filepath)


def save_json_file(data: Any, filepath: Union[str, Path], indent: int = 2) -> None:
    """Save data to JSON file"""
    JSONHandler.save(data, filepath, indent)


def load_yaml_config(filepath: Union[str, Path]) -> Any:
    """Load YAML config file"""
    return YAMLHandler.load(filepath)


def save_yaml_config(data: Any, filepath: Union[str, Path]) -> None:
    """Save data to YAML config file"""
    YAMLHandler.save(data, filepath)


def read_csv_data(
    filepath: Union[str, Path], delimiter: str = ",", encoding: str = "utf-8"
) -> List[Dict[str, Any]]:
    """Read CSV data"""
    return CSVHandler.load(filepath, delimiter, encoding)


def write_csv_data(
    data: List[Dict[str, Any]],
    filepath: Union[str, Path],
    fieldnames: Optional[List[str]] = None,
    delimiter: str = ",",
    encoding: str = "utf-8",
) -> None:
    """Write data to CSV"""
    CSVHandler.save(data, filepath, fieldnames, delimiter, encoding)
