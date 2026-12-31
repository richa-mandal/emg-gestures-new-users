"""Download the open recordings into data/3DC (about 570 MB). Needs git."""

import subprocess
from pathlib import Path

if __name__ == "__main__":
    if not Path("data/3DC").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/LibEMG/3DCDataset", "data/3DC"], check=True
        )
