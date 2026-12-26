"""Regenerate the public synthetic phantom from seed 42. No clinical files are read."""
import gzip
from pathlib import Path
from mri_app.server import encode
from mri_app.phantom import study

if __name__ == "__main__":
    payload = encode(study(), True)
    Path("docs/phantom.bin").write_bytes(gzip.compress(payload, compresslevel=6, mtime=0))
