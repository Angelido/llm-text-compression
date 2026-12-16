"""data.py — Text file I/O helpers."""
from pathlib import Path


# ============ Read Data ============
def read_data(
    file_path: str | Path, 
    encoding: str
) -> str:
    """
    Read a text file and return its full content as a single string.

    Parameters
    ----------
    file_path : str | Path
        Path to the text file.
    encoding : str, optional
        File encoding

    Returns
    -------
    str
        Full text content of the file.
    """
    path = Path(file_path)

    with path.open("r", encoding=encoding, errors="strict") as f:
        text = f.read()

    return text