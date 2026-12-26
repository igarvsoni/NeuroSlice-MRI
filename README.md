# NeuroSlice MRI

[Open the interactive viewer](https://igarvsoni.github.io/NeuroSlice-MRI/)

Explore four MRI contrasts in synchronized axial, coronal and sagittal planes. Rotate the 3D segmentation, hide regions, adjust contrast and export a self-contained HTML report. The opening study is a deterministic synthetic phantom generated with seed 42.

### Browser edition

Open MRI reads four de-identified NIfTI-1 files plus an existing mask on your device. No file is submitted to a remote API. The viewer accepts little-endian NIfTI-1 (.nii or .nii.gz), 1 mm isotropic, skull-stripped and co-registered, 240 × 240 × 155 in the UPENN LPS atlas. The affine has diagonal −1, −1, +1 and translation 0, 239, 0 mm. Select T1, T1ce, T2 and FLAIR from the same examination. Review anatomical alignment manually.

Use labels 0 background, 1 non-enhancing or necrotic core, 2 peritumoral signal, and 3 or 4 enhancing tumour. The viewer computes volumes from the original voxel counts. The 1 mm contraction and expansion are simulated sensitivity checks. Reports contain slice images and should stay private.

To serve the browser edition locally, run `python -m http.server 8080 --bind 127.0.0.1 --directory docs` and visit http://127.0.0.1:8080/. To regenerate the synthetic asset, run `python build_demo.py` with the dependencies below.

### Local CPU segmentation

The Python edition runs the frozen four-channel, 32-filter MONAI SegResNet on loopback. It requires the original authorized Fold 00 epoch-15 checkpoint, provenance receipts, frozen configuration, recipe and private exclusion inventory. These are intentionally external to this repository. The original research installation can point NEUROSLICE_ARTIFACT_ROOT at the directory containing its configs, data/manifests and outputs directories. The required relative paths and SHA-256 pins are in inference/research_viewer.py. The synthetic study works without weights.

```bash
python -m pip install -r requirements.txt
export NEUROSLICE_ARTIFACT_ROOT=/absolute/path/to/authorized/artifacts
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m mri_app.server
```

Open http://127.0.0.1:8765/ and use Open MRI with the four aligned scans. The server checks the input grid, exact candidate-file exclusions and model integrity. The operator must verify patient eligibility, sequencing and alignment. Use only authorized research data. Keep the server bound to loopback.

### Verification

Run `python -m unittest discover -s tests` for synthetic regression checks. With the authorized private artifacts available, `python -m mri_app.verify` exercises the complete CPU inference path using a generated phantom.

NeuroSlice is a research viewer derived from the GBM-ProgNet imaging workflow. It has no validated diagnostic or prognostic indication. It contains no patient images, clinical records, private model weights or survival predictions.
