from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlretrieve


DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

RAW_DATA_DIR = Path("data/raw")
RAW_DATA_PATH = RAW_DATA_DIR / "heart_disease_cleveland.csv"


def download_dataset(
    output_path: Path = RAW_DATA_PATH,
    force: bool = False,
) -> Path:
    """
    Download the processed Cleveland Heart Disease dataset from UCI.

    Parameters
    ----------
    output_path : Path
        Destination path for the raw dataset.

    force : bool
        If True, download the dataset even when the file already exists.

    Returns
    -------
    Path
        Path to the downloaded dataset.

    Raises
    ------
    RuntimeError
        If the dataset cannot be downloaded.
    """

    output_path = Path(output_path)

    if output_path.exists() and not force:
        print(f"Dataset already exists: {output_path}")
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Downloading Heart Disease dataset...")
    print(f"Source: {DATASET_URL}")

    try:
        urlretrieve(DATASET_URL, output_path)

    except (HTTPError, URLError, OSError) as exc:
        if output_path.exists():
            output_path.unlink()

        raise RuntimeError(
            f"Failed to download dataset from UCI: {exc}"
        ) from exc

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(
            "Dataset download completed, but the downloaded file is empty."
        )

    print(f"Dataset saved to: {output_path}")
    print(f"File size: {output_path.stat().st_size:,} bytes")

    return output_path
