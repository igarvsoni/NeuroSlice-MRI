"""Physical tumour volumes from the raw four-class prediction."""

import math

import numpy as np

REGIONS = {"wt": (1, 2, 3), "tc": (1, 3), "et": (3,)}


def volumes_from_counts(counts, voxel_ml):
    if (len(counts) != 4 or any(type(n) is not int or n < 0 for n in counts)
            or not sum(counts) or not math.isfinite(voxel_ml) or voxel_ml <= 0):
        raise ValueError("Invalid prediction counts or physical voxel volume")
    volumes = {f"{name}_ml": sum(counts[label] for label in labels) * voxel_ml
               for name, labels in REGIONS.items()}
    wt, tc, et = (volumes[f"{name}_ml"] for name in REGIONS)
    if not math.isfinite(wt) or not wt >= tc >= et >= 0:
        raise ValueError("Tumour volumes must be finite and nested")
    return {**volumes, "tc_over_wt": tc / wt if wt else None,
            "et_over_wt": et / wt if wt else None, "log1p_wt_ml": math.log1p(wt)}


def extract_volumes(mask, affine, *, spatial_unit):
    mask, affine = np.asarray(mask), np.asarray(affine, dtype=float)
    if (mask.ndim != 3 or not mask.size or mask.dtype.kind not in "iu"
            or mask.min() < 0 or mask.max() > 3):
        raise ValueError("A successful raw argmax mask must have integer labels 0–3")
    if (spatial_unit != "mm" or affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0, 0, 0, 1], atol=1e-8, rtol=0)):
        raise ValueError("Native affine with explicit millimetre units is required")
    voxel_ml = float(abs(np.linalg.det(affine[:3, :3])) / 1000)
    counts = np.bincount(mask.ravel().astype(np.intp), minlength=4).tolist()
    return {"label_counts": counts, "voxel_ml": voxel_ml,
            **volumes_from_counts(counts, voxel_ml)}
