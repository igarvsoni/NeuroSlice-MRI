"""In-memory, CPU-only segmentation for standalone, de-identified research uploads.

The user verifies the visit, modality identities and alignment. This interface has
no patient selector, clinical inputs, outcome analysis, or Design C cache writes.
"""
import gzip
from hashlib import sha256
import io
import zlib

import nibabel as nib
import numpy as np
from scipy import ndimage
import torch

import os
from pathlib import Path

from monai.networks.nets import SegResNet
from monai.inferers import SlidingWindowInferer
from utils.design_c_features import extract_volumes
from utils.provenance import file_sha256, read, seal, verified_checkpoint_bytes

ARTIFACTS = Path(os.environ.get("NEUROSLICE_ARTIFACT_ROOT", "private"))
CENSUS = ARTIFACTS / "data/manifests/design_c/v1"
CONFIG = ARTIFACTS / "configs/segmentation_phase_2b_selected.yaml"
CHECKPOINT = ARTIFACTS / "outputs/upenn_segmentation/expanded147_epoch18/epoch15/weights.pth"
RECIPE = ARTIFACTS / "outputs/upenn_segmentation/expanded147_fold01/fixed_recipe.json"
CHECKPOINT_SHA = 'e6126d4214c87dbe86c44998bca736b2046fba1a97367f5f4db11bd27e4fc566'
INDEX_SHA = '140b31d3eb5b3e8b7c80e0aba817364ccf5b158ea4b0baaa5500966ecb62f410'
RECIPE_SHA = 'e19db87a2dd6bfce251c2b6d509009c1cb0a479f158f77d4e03ad4f4913c489a'
CHANNELS = ('t1', 't1ce', 't2', 'flair')
NATIVE_SHAPE = (240, 240, 155)
ROI = (128, 128, 128)
MAX_IMAGE_BYTES = 72 * 1024 * 1024
ATLAS_AFFINE = np.diag([-1., -1., 1., 1.])
ATLAS_AFFINE[1, 3] = 239.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def geometry(image):
    if len(image.shape) != 3 or min(image.shape) <= 1:
        raise ValueError("not_a_nontrivial_3d_volume")
    affine = image.affine
    if affine is None or not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3, :3])) < 1e-8:
        raise ValueError("invalid_affine")
    spacing = image.header.get_zooms()[:3]
    if min(spacing) <= 0 or not np.allclose(spacing, nib.affines.voxel_sizes(affine), atol=1e-5):
        raise ValueError("affine_and_header_spacing_disagree")
    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)
    if (not qcode and not scode) or (qcode and scode and not np.allclose(qform, sform, atol=1e-4)):
        raise ValueError("missing_or_conflicting_affine_codes")
    return {"shape": list(image.shape), "spacing": [float(v) for v in spacing], "affine": affine.tolist(),
            "axis_codes": list(nib.aff2axcodes(affine)), "spatial_unit": image.header.get_xyzt_units()[0],
            "qform_code": int(qcode), "sform_code": int(scode)}


def compare_grid(reference, other):
    if (reference["shape"] != other["shape"] or
            not np.allclose(reference["affine"], other["affine"], rtol=0, atol=1e-4)):
        raise ValueError("modalities_and_mask_use_different_grids")


def channel_support(image):
    # The distributed z-scored images encode air as a channel-specific offset.
    corners = image[:, ::max(image.shape[1] - 1, 1), ::max(image.shape[2] - 1, 1),
                    ::max(image.shape[3] - 1, 1)].reshape(image.shape[0], -1)
    air = corners.median(dim=1).values[:, None, None, None]
    tolerance = 1e-5 * air.abs().clamp(min=1)
    return (image - air).abs() > tolerance


def brain_zscore(image):
    supported = channel_support(image)
    result = image.clone()
    for index, mask in enumerate(supported):
        voxels = image[index][mask]
        if voxels.numel() == 0 or not torch.isfinite(voxels).all():
            raise ValueError("A structural MRI channel has empty or nonfinite in-brain support")
        std = voxels.std(unbiased=False)
        if std < 1e-6:
            raise ValueError("A structural MRI channel has constant in-brain intensity")
        result[index].zero_()
        result[index][mask] = ((voxels - voxels.mean()) / std).clamp(-8, 8)
    return result


def prepare_images(images, *, expected_shape=NATIVE_SHAPE):
    require(set(images) == set(CHANNELS), "Exactly four structural channels are required")
    reference = images[CHANNELS[0]]
    native = geometry(reference)
    arrays = []
    for modality in CHANNELS:
        image = images[modality]
        grid = geometry(image)
        compare_grid(native, grid)
        require(tuple(grid["shape"]) == expected_shape and grid["spatial_unit"] == "mm"
                and grid["axis_codes"] == ["L", "P", "S"] and np.allclose(grid["spacing"], 1),
                "Structural MRI differs from the native UPENN atlas")
        arrays.append(image.get_fdata(dtype=np.float32))
    raw = torch.from_numpy(np.stack(arrays))
    require(torch.isfinite(raw).all().item(), "Nonfinite structural MRI")
    require(not torch.count_nonzero(raw[:, ::raw.shape[1]-1, ::raw.shape[2]-1, ::raw.shape[3]-1]).item(),
            "Atlas corners violate the zero-air normalization policy")
    return brain_zscore(raw), reference


def _frozen_model(device):
    context = read(CHECKPOINT.parent.parent / "context.json")
    payload, receipt = verified_checkpoint_bytes(
        CHECKPOINT, {k: v for k, v in context.items() if k != "fingerprint"})
    recipe = read(RECIPE)
    require(recipe["fingerprint"] == RECIPE_SHA and receipt["checkpoint_sha256"] == CHECKPOINT_SHA
            and file_sha256(CONFIG) == recipe["config_sha256"], "Frozen checkpoint or configuration differs")
    archived = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    require(archived["epoch"] == 15, "Unexpected model epoch")
    model = SegResNet(spatial_dims=3, in_channels=4, out_channels=4, init_filters=32,
                      blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1), dropout_prob=0.2,
                      act="relu", norm="instance")
    model.load_state_dict(archived["model_state"], strict=True)
    require(sum(parameter.numel() for parameter in model.parameters()) == recipe["parameter_count"],
            "Model parameter count differs from the frozen recipe")
    return model.requires_grad_(False).eval().to(device)


@torch.inference_mode()
def predict_mask(model, normalized, *, device, overlap):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "Segmentation model must be frozen and in evaluation mode")
    inferer = SlidingWindowInferer(ROI, 1, overlap, mode="gaussian", sw_device=device,
                                    device=torch.device("cpu"))
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = inferer(normalized[None], model)
    require(tuple(logits.shape) == (1, 4, *normalized.shape[1:]) and torch.isfinite(logits).all().item(),
            "Inference returned invalid logits or lost the native grid")
    return logits.argmax(dim=1)[0].numpy().astype(np.uint8)


def _decode(payload: bytes) -> nib.Nifti1Image:
    """Bound decompression and validate the header before materializing any voxels."""
    require(isinstance(payload, bytes) and 352 <= len(payload) <= MAX_IMAGE_BYTES,
            "Each upload must be a complete NIfTI-1 volume under 72 MiB.")
    try:
        if payload.startswith(b"\x1f\x8b"):
            with gzip.GzipFile(fileobj=io.BytesIO(payload)) as stream:
                payload = stream.read(MAX_IMAGE_BYTES + 1)
        if not 352 <= len(payload) <= MAX_IMAGE_BYTES or payload[344:348] != b"n+1\0":
            raise ValueError
        header = nib.Nifti1Header(payload[:348], check=False)
        if header.get_data_shape() != NATIVE_SHAPE:
            raise ValueError
        dtype = header.get_data_dtype()
        offset = float(header["vox_offset"])
        if (dtype.kind not in "iuf" or dtype.itemsize > 8 or not offset.is_integer()
                or offset < 352 or offset + np.prod(NATIVE_SHAPE) * dtype.itemsize != len(payload)
                or header["bitpix"] != dtype.itemsize * 8):
            raise ValueError
        # Read only the image payload. Skip unneeded, potentially identifying extensions.
        header.set_data_offset(352)
        image = nib.Nifti1Image.from_bytes(header.binaryblock + bytes(4) + payload[int(offset):])
        grid = geometry(image)
        if grid["spatial_unit"] != "mm" or not np.allclose(
                image.affine[:3, :3], ATLAS_AFFINE[:3, :3], rtol=0, atol=1e-5):
            raise ValueError
    except (ValueError, TypeError, OverflowError, KeyError, IndexError, EOFError, OSError,
            zlib.error, nib.spatialimages.HeaderDataError, nib.filebasedimages.ImageFileError) as exc:
        raise ValueError("Expected a valid 240 × 240 × 155 NIfTI-1 scan on the 1 mm LPS grid.") from exc
    return image


def _display(raw):
    """Window for display only. The network uses the original image intensities."""
    support = raw != 0
    low, high = np.percentile(raw[support], [1, 99])
    if high <= low:
        low, high = raw[support].min(), raw[support].max()
    scaled = np.clip((raw - low) / max(float(high - low), 1e-6), 0, 1)
    scaled[~support] = 0
    return (scaled * 255).astype(np.uint8)


def _sensitivity(mask, support, voxel_ml):
    # Six face neighbours are precisely the centres within 1 mm on the verified grid.
    wt = mask > 0
    expanded = wt | (ndimage.binary_dilation(wt) & support)
    return {"eroded_wt_ml": np.count_nonzero(ndimage.binary_erosion(wt)) * voxel_ml,
            "dilated_wt_ml": np.count_nonzero(expanded) * voxel_ml}


def _candidate_digests():
    inventory = read(CENSUS / "acquisition_candidates.json")
    index = read(CENSUS / "index.json")
    require(index["fingerprint"] == INDEX_SHA
            and index["roles"]["acquisition_candidates"] == inventory["fingerprint"]
            and inventory["binding"]["checkpoint_sha256"] == CHECKPOINT_SHA,
            "Invalid exclusion inventory")
    return {item["sha256"] for case in inventory["records"] for item in case["files"]}


def segment(files: dict[str, bytes]):
    """Return the native mask, local viewer intensities and measurements in memory."""
    require(set(files) == set(CHANNELS), "Choose one T1, T1ce, T2 and FLAIR scan.")
    images = {key: _decode(files[key]) for key in CHANNELS}
    require(np.allclose(images["t1"].affine, ATLAS_AFFINE, rtol=0, atol=1e-4),
            "The T1 origin differs from the training atlas. Check the preprocessing.")
    digests = {key: sha256(files[key]).hexdigest() for key in CHANNELS}
    try:
        excluded = _candidate_digests()
    except (OSError, ValueError, KeyError) as exc:
        raise RuntimeError("The local exclusion inventory could not be verified.") from exc
    require(excluded.isdisjoint(digests.values()), "This input belongs to a restricted research cohort.")
    normalized, reference = prepare_images(images)
    fingerprints = {sha256(channel.numpy().tobytes()).digest() for channel in normalized}
    require(len(fingerprints) == len(CHANNELS), "Duplicate input. Check the four modality assignments.")
    support = np.zeros(NATIVE_SHAPE, dtype=bool)
    display = {}
    for key, image in images.items():
        raw = image.get_fdata(dtype=np.float32)
        support |= raw != 0
        display[key] = _display(raw)
    try:
        device = torch.device("cpu")
        model = _frozen_model(device)
        recipe = read(RECIPE)
        require(recipe["fingerprint"] == RECIPE_SHA, "Recipe changed during analysis")
        overlap = recipe["validation"]["sw_overlap"]
        mask = predict_mask(model, normalized, device=device, overlap=overlap)
        require(mask.shape == reference.shape, "Invalid prediction geometry")
        features = extract_volumes(mask, reference.affine, spatial_unit="mm")
    except (KeyError, OSError, ValueError, RuntimeError, EOFError) as exc:
        raise RuntimeError("Model or output verification failed. No segmentation is available.") from exc
    warnings = ["Check anatomical alignment visually. A shared image grid cannot verify registration."]
    if not features["wt_ml"]:
        warnings.append("The model produced an empty mask. Review all sequences and input quality.")
    if np.any((mask > 0) & ~support):
        warnings.append("Some predicted voxels lie outside nonzero MRI support. Review the boundaries.")
    provenance = seal({"checkpoint_sha256": CHECKPOINT_SHA, "recipe": RECIPE_SHA,
                       "precision": "cpu_fp32", "channels": list(CHANNELS), "roi": list(ROI),
                       "overlap": overlap, "normalization": "brain_zscore", "mask_policy": "raw_argmax",
                       "input_sha256": digests, "mask_sha256": sha256(mask.tobytes()).hexdigest()})
    return {"images": display, "mask": mask, "affine": reference.affine.copy(), "features": features,
            "provenance": provenance, "warnings": warnings,
            "sensitivity": _sensitivity(mask, support, features["voxel_ml"])}
