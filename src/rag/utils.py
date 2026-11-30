"""Utilitaires généraux : hashing, nommage, fingerprinting de fichiers."""

import hashlib
import json
import re
from pathlib import Path


def _hash(s: str, n: int = 10) -> str:
    """
    Computes a truncated SHA1 hex digest of the input string.

    PARAMETERS
    ----------
        (str) s:
            The string to hash; it is encoded as UTF-8 before hashing.

        (int) n:
            (default: 10)
            The number of hexadecimal characters to keep from the digest;
            defaults to 10.

    RETURNS
    -------
        (str) return[0]:
            The first n characters of the SHA1 hex digest of s.

    RAISES
    ------
        None
    """
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:n]


def _safe_name(s: str) -> str:
    """
    Normalizes a string into a safe identifier by lowercasing, trimming,
    and replacing invalid characters with hyphens.

    PARAMETERS
    ----------
        (str) s:
            The input string to sanitize.

    RETURNS
    -------
        (str) return[0]:
            The sanitized string with only lowercase letters, digits,
            hyphens, and underscores, with no leading or trailing hyphens.

    RAISES
    ------
        None
    """
    s = str(s).strip().lower()
    s = re.sub(r"[^a-z0-9\-_]+", "-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s


def _file_fingerprint(path: Path) -> str:
    """
    Computes a short fingerprint for a file based on its path, size, and
    modification time, falling back to unknown metadata if stat fails.

    PARAMETERS
    ----------
        (Path) path:
            The filesystem path to fingerprint.

    RETURNS
    -------
        (str) return[0]:
            A 16-character hexadecimal digest representing the file
            fingerprint.

    RAISES
    ------
        None
    """
    try:
        st = path.stat()
        payload = f"{path.as_posix()}\n{st.st_size}\n{int(st.st_mtime)}"
    except Exception:
        payload = f"{path.as_posix()}\n?\n?"
    return _hash(payload, n=16)


def _dir_docs_fingerprint(doc_dir: Path) -> str:
    """
    Computes a deterministic fingerprint for a documentation directory by
    hashing the file fingerprints of all non-hidden files found
    recursively under it.

    PARAMETERS
    ----------
        (Path) doc_dir:
            The directory to scan recursively for documentation files.

    RETURNS
    -------
        (str) return[0]:
            A 16-character hash string representing the aggregated
            contents of the directory.

    RAISES
    ------
        None
    """
    items: list[str] = []
    for p in sorted(doc_dir.rglob("*")):
        if not p.is_file():
            continue
        # ignore hidden files
        if p.name.startswith("."):
            continue
        items.append(_file_fingerprint(p))
    return _hash("\n".join(items), n=16)


# ---------------------------------------------------------------------------
# Gestion du manifeste d'ingestion
# ---------------------------------------------------------------------------


def _manifest_path(db_dir: Path) -> Path:
    """
    Constructs the path to the manifest.json file within the given
    database directory.

    PARAMETERS
    ----------
        (Path) db_dir:
            The database directory in which the manifest file resides.

    RETURNS
    -------
        (Path) return[0]:
            The full path to the manifest.json file.

    RAISES
    ------
        None
    """
    return db_dir / "manifest.json"


def _load_manifest(db_dir: Path) -> dict | None:
    """
    Loads the manifest JSON from the manifest file in the given database
    directory, or None if missing or invalid.

    PARAMETERS
    ----------
        (Path) db_dir:
            The database directory whose manifest file should be loaded.

    RETURNS
    -------
        (dict | None) return[0]:
            The parsed manifest dictionary, or None if the file does not
            exist or cannot be parsed.

    RAISES
    ------
        None
    """
    path = _manifest_path(db_dir)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_manifest(db_dir: Path, manifest: dict) -> None:
    """
    Writes the manifest dictionary to a JSON file in the given database
    directory, creating the directory if needed; failures are silently
    ignored.

    PARAMETERS
    ----------
        (Path) db_dir:
            The directory where the manifest file will be written; created
            if it does not exist.

        (dict) manifest:
            The dictionary containing the manifest data to serialize to
            JSON.

    RETURNS
    -------
        None

    RAISES
    ------
        None
    """
    try:
        db_dir.mkdir(parents=True, exist_ok=True)
        _manifest_path(db_dir).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except Exception:
        # A manifest write failure should not break the pipeline.
        pass
