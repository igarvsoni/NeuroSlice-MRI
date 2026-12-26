"""Opt-in CPU integration check using a generated four-channel study."""

import gzip
import io
import json

import nibabel as nib
import numpy as np

from inference.research_viewer import ATLAS_AFFINE, CHECKPOINT_SHA, NATIVE_SHAPE
from mri_app import phantom, server
from inference.research_viewer import require
from utils.design_c_features import extract_volumes
from utils.provenance import verify_seal


def check():
    data = {"authorized": "yes"}
    for channel, image in phantom.study()["images"].items():
        voxels = np.zeros(NATIVE_SHAPE, dtype=np.uint8)
        voxels[28:212, 12:228, 1:153] = image
        scan = nib.Nifti1Image(voxels, ATLAS_AFFINE)
        scan.header.set_xyzt_units("mm")
        content = gzip.compress(scan.to_bytes(), compresslevel=1)
        data[channel] = (io.BytesIO(content), channel + ".nii.gz")

    origin = f"http://127.0.0.1:{server.PORT}"
    reply = server.app.test_client().post("/api/segment", base_url=origin,
                                          headers={"Origin": origin}, data=data)
    require(reply.status_code == 200, f"Synthetic request failed with HTTP {reply.status_code}")
    raw = gzip.decompress(reply.data)
    offset = 4 + int.from_bytes(raw[:4], "little")
    header = json.loads(raw[4:offset])
    verify_seal(header["provenance"])
    require(not header["demo"] and tuple(header["shape"]) == NATIVE_SHAPE
            and header["provenance"]["checkpoint_sha256"] == CHECKPOINT_SHA,
            "Unexpected model or synthetic demo response")
    size = int(np.prod(NATIVE_SHAPE))
    mask = np.frombuffer(raw, offset=offset + 4 * size, count=size, dtype="u1").reshape(NATIVE_SHAPE)
    require(extract_volumes(mask, ATLAS_AFFINE, spatial_unit="mm") == header["features"],
            "Native measurements differ from returned mask")
    return {"status": reply.status_code, "synthetic": True, "shape": mask.shape, "verified": True,
            "labels": np.unique(mask).tolist(), "surfaces": len(header["surfaces"])}


if __name__ == "__main__":
    print(json.dumps(check()))
