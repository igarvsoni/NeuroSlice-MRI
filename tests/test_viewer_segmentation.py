"""Exercise upload to native measurements without private artifacts or model inference."""

import gzip
from functools import partial
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

import nibabel as nib
import numpy as np

from inference import research_viewer as viewer
from utils.provenance import verify_seal


class ViewerSegmentationTests(TestCase):
    def setUp(self):
        self.shape = (15, 18, 21)
        rng = np.random.default_rng(42)
        self.files = {}
        for channel in reversed(viewer.CHANNELS):
            data = np.zeros(self.shape, dtype=np.float32)
            data[1:-1, 1:-1, 1:-1] = rng.random((13, 16, 19))
            image = nib.Nifti1Image(data, viewer.ATLAS_AFFINE)
            image.header.set_xyzt_units("mm")
            self.files[channel] = image.to_bytes()
        self.enterContext(patch.object(viewer, "NATIVE_SHAPE", self.shape))
        prepare = partial(viewer.prepare_images, expected_shape=self.shape)
        self.enterContext(patch.object(viewer, "prepare_images", prepare))
        self.excluded = self.enterContext(patch.object(viewer, "_candidate_digests", return_value=set()))
        self.model = self.enterContext(patch.object(viewer, "_frozen_model"))

    def test_native_measurements_and_boundary_stress(self):
        mask = np.zeros(self.shape, dtype=np.uint8)
        mask[3:8, 4:9, 5:10] = 2
        mask[4:7, 5:8, 6:9] = 1
        mask[5, 6, 7] = 3
        recipe = {"fingerprint": viewer.RECIPE_SHA, "validation": {"sw_overlap": .5}}
        with patch.object(viewer, "read", return_value=recipe), \
                patch.object(viewer, "predict_mask", return_value=mask) as predict:
            result = viewer.segment(self.files)
        verify_seal(result["provenance"])
        self.assertEqual(result["features"]["label_counts"], [mask.size - 125, 26, 98, 1])
        self.assertEqual(result["sensitivity"], {"eroded_wt_ml": .027, "dilated_wt_ml": .275})
        self.assertEqual(tuple(result["images"]), viewer.CHANNELS)
        self.assertEqual(predict.call_args.args[1].shape, (4, *self.shape))
        np.testing.assert_array_equal(result["affine"], viewer.ATLAS_AFFINE)

    def test_duplicate_content_across_containers(self):
        self.files["t1ce"] = gzip.compress(self.files["t1"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            viewer.segment(self.files)
        self.model.assert_not_called()

    def test_restricted_upload_stops_before_model(self):
        self.excluded.return_value = {sha256(self.files["t2"]).hexdigest()}
        with self.assertRaisesRegex(ValueError, "restricted"):
            viewer.segment(self.files)
        self.model.assert_not_called()
