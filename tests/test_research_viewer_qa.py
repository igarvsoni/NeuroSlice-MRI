"""Synthetic checks at the NIfTI upload boundary. No predictor or archive required."""

import gzip
import io
import json
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

from inference import research_viewer
from mri_app import server
from utils.design_c_features import extract_volumes


class ViewerInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        values = np.zeros((240, 240, 155), dtype=np.int16)
        values[41:45, 78:85, 99:104] = np.arange(140).reshape(4, 7, 5)
        cls.affine = np.diag([-1., -1., 1., 1.])
        cls.affine[1, 3] = 239.
        image = nib.Nifti1Image(values, cls.affine)
        image.header.set_xyzt_units("mm")
        cls.payload = image.to_bytes()

    def test_plain_and_gzip_keep_asymmetric_voxel_coordinates(self):
        for payload in (self.payload, gzip.compress(self.payload, compresslevel=1)):
            image = research_viewer._decode(payload)
            self.assertEqual(image.shape, (240, 240, 155))
            np.testing.assert_allclose(image.affine, self.affine)
            self.assertEqual(image.dataobj[44, 84, 103], 139)
            self.assertEqual(image.dataobj[103, 84, 44], 0)

    def test_rejects_incomplete_nifti_and_corrupt_gzip(self):
        for payload in (b"", self.payload[:348], self.payload[:-2],
                        gzip.compress(self.payload, compresslevel=1)[:-6]):
            with self.subTest(size=len(payload)), self.assertRaises(ValueError):
                research_viewer._decode(payload)

    def test_rejects_unknown_units_and_conflicting_spatial_forms(self):
        image = nib.Nifti1Image.from_bytes(self.payload)
        image.header.set_xyzt_units("unknown")
        with self.assertRaises(ValueError):
            research_viewer._decode(image.to_bytes())
        image.header.set_xyzt_units("mm")
        shifted = self.affine.copy()
        shifted[0, 3] = 2.
        image.set_qform(shifted, code=1)
        with self.assertRaises(ValueError):
            research_viewer._decode(image.to_bytes())

    def test_rejects_invalid_orientation_and_spacing(self):
        image = nib.Nifti1Image.from_bytes(self.payload)
        for axes in ((1., 1., 1.), (-1., -1., 2.)):
            affine = np.diag([*axes, 1.])
            image.set_sform(affine, code=1)
            image.set_qform(affine, code=1)
            with self.subTest(axes=axes), self.assertRaises(ValueError):
                research_viewer._decode(image.to_bytes())

    def test_missing_t1ce_cannot_be_replaced_with_another_channel(self):
        with self.assertRaises(ValueError):
            research_viewer.segment(dict.fromkeys(("t1", "adc", "t2", "flair"), self.payload))


class ViewerTransportTests(unittest.TestCase):
    def setUp(self):
        self.client = server.app.test_client()
        self.origin = f"http://127.0.0.1:{server.PORT}"

    def test_local_pages_and_assets(self):
        for path in ("/", "/viewer.html"):
            response = self.client.get(path, base_url=self.origin)
            self.assertIn(b'data-mode="local"', response.data)
        for asset in ("analysis.js", "reports.js", "home.js", "preview.webp", "study.js"):
            with self.client.get("/"+asset, base_url=self.origin) as response:
                self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.get("/server.py", base_url=self.origin).status_code, 404)

    def test_no_reference_allowed_in_segmentation(self):
        data = {key: (io.BytesIO(key.encode()), key+".nii") for key in (*server.CHANNELS, "mask")}
        data["authorized"] = "yes"
        with patch.object(research_viewer, "segment") as predict:
            response = self.client.post("/api/segment", data=data, base_url=self.origin,
                                        headers={"Origin": self.origin})
            self.assertIn(response.status_code, (400, 413))
            predict.assert_not_called()

    def submit(self):
        data = {key: (io.BytesIO(key.encode()), "private-study.nii") for key in server.CHANNELS}
        data["authorized"] = "yes"
        return self.client.post("/api/segment", data=data, base_url=self.origin,
                                headers={"Origin": self.origin})

    def test_requires_local_origin_and_research_confirmation(self):
        with patch.object(research_viewer, "segment") as predict:
            response = self.client.post("/api/segment", base_url=self.origin)
            self.assertEqual(response.status_code, 403)
            response = self.client.post("/api/segment", base_url=self.origin,
                                        headers={"Origin": self.origin})
            self.assertEqual(response.status_code, 400)
            predict.assert_not_called()

    def test_unavailable_model_never_returns_phantom_or_source_identifiers(self):
        with patch.object(research_viewer, "segment", side_effect=RuntimeError("private source")):
            response = self.submit()
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(b"private", response.data)
        self.assertIn("no-store", response.headers["Cache-Control"])

    def test_empty_prediction_preserves_channels_and_undefined_ratios(self):
        mask = np.zeros((7, 8, 9), dtype=np.uint8)
        images = {key: mask + i for i, key in enumerate(("t1", "t1ce", "t2", "flair"), start=1)}
        affine = np.diag([-1., -1., 1., 1.])
        result = dict(images=images, mask=mask, affine=affine, provenance={"source": "fixture"},
                      sensitivity={"eroded_wt_ml": 0., "dilated_wt_ml": 0.},
                      features=extract_volumes(mask, affine, spatial_unit="mm"), warnings=[])
        with patch.object(research_viewer, "segment", return_value=result):
            response = self.submit()
        self.assertEqual(response.status_code, 200)
        payload = gzip.decompress(response.data)
        self.assertNotIn(b"private-study", payload)
        start = 4 + int.from_bytes(payload[:4], "little")
        metadata = json.loads(payload[4:start])
        self.assertFalse(metadata["demo"])
        self.assertEqual(metadata["surfaces"], [])
        self.assertIsNone(metadata["features"]["et_over_wt"])
        self.assertIsNone(metadata["features"]["tc_over_wt"])
        self.assertEqual(payload[start:], b"".join(image.tobytes() for image in [*images.values(), mask]))
