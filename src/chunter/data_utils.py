"""
Utility functions for downloading and uncompressing data files.
"""

import gzip
import os
import shutil
import urllib.request


def download_data(url, out_path, uncompress=False):
    """
    Download a file from a URL to a specified output path. If uncompress is True
    and the file is a .gz file, it will be uncompressed after download. If the file
    already exists at the output path, it will not be downloaded again.

    Parameters:
    -----------
    url : str
        The URL of the file to download.
    out_path : str
        The directory where the file should be saved.
    uncompress : bool, optional
        Whether to uncompress the file if it is a .gz file. Default is False.

    Returns:
    --------
    out_file : str
        The path to the downloaded (and possibly uncompressed) file.
    """
    if uncompress:
        return download_data_and_uncompress(url, out_path)

    filename = os.path.basename(url)
    out_file = os.path.join(out_path, filename)

    if os.path.exists(out_file):
        return out_file

    if not os.path.exists(out_path):
        os.makedirs(out_path)

    urllib.request.urlretrieve(url, out_file)

    return out_file


def download_data_and_uncompress(url, out_path):
    """
    Download a .gz file from a URL to a specified output path and uncompress it.
    If the uncompressed file already exists at the output path, it will not be
    downloaded again.

    Parameters:
    -----------
    url : str
        The URL of the .gz file to download.
    out_path : str
        The directory where the uncompressed file should be saved.

    Returns:
    --------
    out_file : str
        The path to the downloaded and uncompressed file.
    """
    if not url.endswith(".gz"):
        raise ValueError("URL must point to a .gz file if uncompress is True")

    filename = os.path.basename(url)
    gz_file = os.path.join(out_path, filename)
    out_file = os.path.join(out_path, filename[:-3])  # remove .gz

    if os.path.exists(out_file):
        return out_file

    if not os.path.exists(out_path):
        os.makedirs(out_path)

    urllib.request.urlretrieve(url, gz_file)
    uncompress_gz(gz_file, out_file)
    os.remove(gz_file)

    return out_file


def uncompress_gz(gz_path, out_path):
    """
    Uncompress a .gz file.
    """
    with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def download_verified(urls, destination, checksum, *, uncompress=False):
    """Fetch a public file atomically and verify the SHA-256 of its final contents.

    Retry a transient network error through alternate official endpoints. Never
    accept a partial download or overwrite an existing file of unknown origin.
    """
    import hashlib
    import http.client
    import tempfile
    import time
    import urllib.error
    import zlib
    from pathlib import Path

    def digest(path):
        result = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(2**20), b""):
                result.update(chunk)
        return result.hexdigest()

    path = Path(destination)
    if path.exists():
        if digest(path) != checksum:
            raise ValueError(f"Existing file failed SHA-256 verification: {path}")
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    if not urls or isinstance(urls, str):
        raise ValueError("Supply a nonempty sequence of URLs")
    attempts = max(4, len(urls))
    for step in range(attempts):
        url = urls[step % len(urls)]
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            temporary = Path(folder) / "download"
            try:
                with urllib.request.urlopen(url, timeout=180) as source, temporary.open("wb") as dest:
                    shutil.copyfileobj(source, dest, 2**20)
                if uncompress:
                    output = Path(folder) / "uncompressed"
                    uncompress_gz(temporary, output)
                else:
                    output = temporary
                if digest(output) != checksum:
                    raise ValueError(f"SHA-256 mismatch for {url}")
                output.replace(path)
                return path
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                http.client.HTTPException,
                gzip.BadGzipFile,
                zlib.error,
                EOFError,
                ValueError,
            ) as exc:
                if step + 1 == attempts:
                    raise RuntimeError(f"Could not obtain verified contents for {path.name}") from exc
                time.sleep(2**step)
