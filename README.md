# NeuroSlice MRI

[Open the viewer](https://igarvsoni.github.io/NeuroSlice-MRI/viewer.html) · [Compare two masks](https://igarvsoni.github.io/NeuroSlice-MRI/viewer.html#compare) · [Performance dashboard](https://igarvsoni.github.io/NeuroSlice-MRI/#performance) · [Radiology discussion guide](https://igarvsoni.github.io/NeuroSlice-MRI/radiology/)

Inspect brain MRI in three synchronized planes, rotate a 3D tumour surface and compare a segmentation against a reference. The demo opens a synthetic study generated with seed 42. No account, scans or model weights are needed to explore it.

## Try the synthetic study

1. Open the viewer and switch between T1, T1ce, T2 and FLAIR to inspect the same anatomy across contrasts.
2. Open the comparison demo. A simulated 5 mm shift creates visible differences. Choose **Largest discrepancy** to find the axial slice with the most disagreement.
3. Switch between whole tumour, tumour core and enhancing tumour. Check how Dice and volume difference change, then use **Downloads** to export a mask or report.

For a discussion without uploading scans, the [radiology guide](docs/radiology/index.html) has a separate 17-slice synthetic explorer and a printable agenda. It ships with the static site.

## Choose a workflow

| Goal | Where to start | Required inputs |
| --- | --- | --- |
| Explore the demo | Hosted viewer | Included synthetic phantom |
| Inspect a segmentation | Browser edition | Four aligned MRI sequences and a mask |
| Compare masks | Compare panel | Current mask and aligned reference |
| Generate a prediction | Local CPU server | Four aligned sequences and authorized model artifacts |

## Browser edition

Open MRI reads four de-identified NIfTI-1 files plus an existing mask on your device. No file is submitted to a remote API. The viewer accepts little-endian NIfTI-1 (.nii or .nii.gz), 1 mm isotropic, skull-stripped and co-registered, 240 × 240 × 155 in the UPENN LPS atlas. The affine has diagonal −1, −1, +1 and translation 0, 239, 0 mm. Select T1, T1ce, T2 and FLAIR from the same examination. Review anatomical alignment manually.

Use labels 0 background, 1 non-enhancing or necrotic core, 2 peritumoral signal, and 3 or 4 enhancing tumour. The viewer computes volumes from the original voxel counts. The 1 mm contraction and expansion are simulated sensitivity checks. Reports contain slice images and should stay private.

From the repository root, serve the static edition with Python.

```bash
python -m http.server 8080 --bind 127.0.0.1 --directory docs
```

Visit [the viewer](http://127.0.0.1:8080/viewer.html) or [the discussion guide](http://127.0.0.1:8080/radiology/). To regenerate the synthetic asset, run `python build_demo.py` with the dependencies below. Run `python build_preview.py` with Pillow installed to refresh the landing page preview.

## Local CPU segmentation

The Python edition runs the frozen four-channel, 32-filter MONAI SegResNet on loopback. It requires the original authorized Fold 00 epoch-15 checkpoint, provenance receipts, frozen configuration, recipe and private exclusion inventory. These are intentionally external to this repository. The original research installation can point NEUROSLICE_ARTIFACT_ROOT at the directory containing its configs, data/manifests and outputs directories. The required relative paths and SHA-256 pins are in inference/research_viewer.py. The synthetic study works without weights.

```bash
python -m pip install -r requirements.txt
export NEUROSLICE_ARTIFACT_ROOT=/absolute/path/to/authorized/artifacts
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python -m mri_app.server
```

Open http://127.0.0.1:8765/ and use Open MRI with the four aligned scans. The server checks the input grid, exact candidate-file exclusions and model integrity. The operator must verify patient eligibility, sequencing and alignment. Use only authorized research data. Keep the server bound to loopback.

## Compare and export

1. Use a current desktop browser. Begin with the generated phantom or open a de-identified study. In the local app, choose **Run segmentation** to produce a raw prediction, or select **Review an existing mask**. Automatic segmentation requires an authorized local installation.
2. Select **Compare** after loading the current mask. Choose the matching reference and confirm alignment. The comparison runs in the browser. The demo simulates a 5 mm shift of the phantom mask.
3. Select whole tumour (all foreground), tumour core (1 and enhancing) or enhancing tumour (3 internally). Amber marks current-only voxels, pink marks reference-only voxels and mint marks overlap. **Largest discrepancy** jumps to the axial slice with the most extra and missed voxels combined.
4. Read Dice, precision, sensitivity and volume difference for the complete selected region. Δ equals current minus reference. At this grid spacing, 1,000 voxels occupy 1 mL. Two empty masks have undefined Dice, one empty mask gives zero. Precision needs current foreground and sensitivity needs reference foreground. The 3D view always represents the current segmentation.
5. Choose **Downloads**. The NIfTI export preserves the supported grid and maps enhancing tumour to label 4. A new header omits source metadata. PDF and HTML reports capture the three displayed slices. Keep all exports private.

Quality notices flag empty masks, missing enhancement, edge contact, disconnected regions and foreground beyond nonzero image support. Multiple components may be legitimate. Inspect all sequences manually. A shared affine does not verify anatomical registration.

## Interpreting the dashboard

The dashboard reports raw research results from the GBM-ProgNet UPENN five-fold and supplementary replay reports, dated December 2026. Each number describes its selected group.

| Internal group | Mean regional Dice | Interpretation |
| --- | ---: | --- |
| 147 UPENN-GBM cases | 84.18% | One out-of-fold prediction per case from five models |
| 9 linked BraTS cases | 82.37% | Replayed across four models, overlapping the original cohort |
| 2 of those 9 cases | 82.42% | Held out of fitting the local app model |

The 9 and 2 are subsets, so these counts cannot be added. Fold 00 informed model selection. The cross-release links remain provisional. No independent test performance has been established. See [UPENN-GBM](https://www.cancerimagingarchive.net/collection/upenn-gbm/) for source collection details.

## Verification

Run `python -m unittest discover -s tests` for synthetic regression checks. Run `node tests/analysis.test.mjs` with Node 22.18 or newer for the regional metrics and export checks. With Playwright and Chromium installed, `python tests/browser_check.py` runs the viewer offline on generated data and verifies the downloaded voxels and transforms. With the authorized private artifacts available, `python -m mri_app.verify` exercises the complete CPU inference path using a generated phantom.

NeuroSlice is a research viewer derived from the GBM-ProgNet imaging workflow. It has no validated diagnostic or prognostic indication. It contains no patient images, clinical records, private model weights or survival predictions.
