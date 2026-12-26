"""Generate a contact sheet exclusively from the seeded software phantom."""
from pathlib import Path
import gzip
import json
import numpy as np
from PIL import Image


def build():
    raw = gzip.decompress(Path("docs/phantom.bin").read_bytes())
    end = 4 + int.from_bytes(raw[:4], "little")
    info = json.loads(raw[4:end])
    assert info["demo"] and info["provenance"]["source"] == "Synthetic phantom · seed 42"
    shape = tuple(info["shape"])
    images = np.frombuffer(raw, "u1", count=5 * int(np.prod(shape)), offset=end).reshape(5, *shape)
    palette = np.array([[0, 0, 0], [179, 143, 255], [51, 218, 191], [255, 159, 84]])
    views = []
    for z in range(52, 117, 4):
        mask = images[4, :, :, z].T
        planes = []
        for scan in images[:4]:
            plane = scan[:, :, z].T
            rgb = plane[..., None] * np.array([.87, .97, 1.05])
            overlay = .25 * rgb + .75 * palette[mask]
            alpha = np.where(plane > 0, 255, 0)
            planes.append(np.dstack([np.where(mask[..., None] > 0, overlay, rgb), alpha]))
        views.append(np.hstack(planes))
    Image.fromarray(np.clip(np.vstack(views), 0, 255).astype('uint8')).save('docs/preview.webp', quality=88)


if __name__ == '__main__':
    build()
