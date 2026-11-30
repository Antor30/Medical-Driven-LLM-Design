"""Download and extract data.zip from a given URL (handles GitHub blob links)."""

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlparse

# --- Configuration ---------------------------------------------------------
URL = "https://github.com/ThomasPDM/temp-smoke-data/blob/main/data.zip"
DEST_DIR = Path("data")  # Where to extract the contents
ZIP_PATH = Path("data.zip")  # Temporary local filename
# ---------------------------------------------------------------------------


def to_direct_download(url: str) -> str:
    """
    Converts a GitHub blob URL to a direct raw download URL, leaving other
    URLs unchanged.

    PARAMETERS
    ----------
        (str) url:
            The URL to convert, typically a GitHub blob page URL.

    RETURNS
    -------
        (str) return[0]:
            The direct download URL if the input was a GitHub blob URL,
            otherwise the original URL.

    RAISES
    ------
        None
    """
    parsed = urlparse(url)
    if parsed.netloc == "github.com" and "/blob/" in parsed.path:
        new_path = parsed.path.replace("/blob/", "/raw/", 1)
        return f"https://github.com{new_path}"
    return url


def download_file(url: str, dest: Path) -> None:
    """
    Downloads a file from the given URL to the destination path,
    converting to a direct download link first.

    PARAMETERS
    ----------
        (str) url:
            The URL of the file to download.

        (Path) dest:
            The local filesystem path where the downloaded file will be
            saved.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    direct_url = to_direct_download(url)
    print(f"Downloading {direct_url} ...")
    try:
        urllib.request.urlretrieve(direct_url, dest)
    except Exception as e:
        print(f"Download failed: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Saved to {dest} ({dest.stat().st_size:,} bytes)")


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """
    Extracts the contents of a ZIP archive into the destination directory
    and flattens any wrapped data directory.

    PARAMETERS
    ----------
        (Path) zip_path:
            Path to the ZIP file to extract.

        (Path) dest_dir:
            Directory where the ZIP contents will be extracted.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    print(f"Extracting {zip_path} ...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
    except zipfile.BadZipFile as e:
        print(f"Invalid ZIP file: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Extracted to {dest_dir}/")
    _flatten_wrapped_data_dir(dest_dir)


def _flatten_wrapped_data_dir(dest_dir: Path) -> None:
    """
    Moves all contents of the 'data' subdirectory inside dest_dir up into
    dest_dir, then removes the now-empty 'data' directory to normalize the
    directory layout.

    PARAMETERS
    ----------
        (Path) dest_dir:
            The destination directory whose wrapped 'data' subdirectory
            should be flattened.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    wrapped = dest_dir / "data"
    if not wrapped.is_dir():
        return
    for child in wrapped.iterdir():
        shutil.move(str(child), str(dest_dir))
    wrapped.rmdir()
    print("Normalized layout: moved contents of data/ up one level.")


def cleanup() -> None:
    """
    Removes the downloaded ZIP file and the destination directory if they
    exist, printing a message when deleting the directory.

    PARAMETERS
    ----------
        None

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    if DEST_DIR.exists():
        print(f"Removing existing {DEST_DIR}/ ...")
        shutil.rmtree(DEST_DIR)


def main() -> None:
    """
    Downloads and extracts the data zip from the configured URL,
    optionally cleaning up existing data first, and prints progress
    messages.

    PARAMETERS
    ----------
        None

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    print(
        "For now, real experiment data is not available, downloading smoke one for testing."
    )
    parser = argparse.ArgumentParser(
        description="Download and extract data.zip from a URL."
    )
    parser.add_argument(
        "--remove",
        action="store_true",
        help="Remove existing data directory/zip before downloading",
    )
    args = parser.parse_args()

    # Check for existing data
    if (ZIP_PATH.exists() or DEST_DIR.exists()) and not args.remove:
        print(
            "Warning: Existing data found. Use --remove to overwrite.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.remove:
        cleanup()

    DEST_DIR.mkdir(parents=True, exist_ok=True)

    download_file(URL, ZIP_PATH)
    extract_zip(ZIP_PATH, DEST_DIR)

    # Optional: remove the zip after extraction
    ZIP_PATH.unlink()
    print("Done.")


if __name__ == "__main__":
    main()
