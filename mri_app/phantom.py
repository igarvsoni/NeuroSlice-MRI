"""Synthetic LPS phantom with four illustrative contrasts. Contains no patient imagery."""
import numpy as np
from scipy import ndimage as ndi

from utils.design_c_features import extract_volumes


def study():
    rng = np.random.default_rng(42)
    shape = (184, 216, 152)

    def texture(scale):
        dims = np.ceil(np.divide(shape, scale)).astype(int)
        field = rng.standard_normal(dims, dtype=np.float32)
        return ndi.zoom(field, np.divide(shape, dims), order=1)

    x, y, z = (a.astype('f') - n / 2 for a, n in zip(np.ogrid[:184, :216, :152], shape))
    a = x + texture(16) * 2
    b = y + texture(15) * 2
    c = z + texture(16) * 1.5
    radial = np.sqrt((np.abs(a) / 74)**2 + (b / 95)**2 + ((c-6) / 65)**2)
    sulcus = np.abs(ndi.gaussian_filter(texture(9), 1.8))
    rim = np.clip((radial - .66) / .26, 0, 1)
    rad = radial + rim * np.exp(-sulcus * 20) * .16
    brain = (radial < 1.015)
    medial = (np.abs(a) < 1.8) & ((z > 20) | (np.abs(b) > 40))
    # Deep CSF spaces around the midline.
    horn = 6 + .0016 * (b+13)**2
    ventricle = (((np.abs(a)-horn) / 4.8)**2 + ((b-6) / 42)**2
                 + ((c-8 + .008*(b-6)**2) / 8)**2 < 1)
    cortex = (rad > .89) | ((rim > 0) & (sulcus < rim*.25 + .15))
    fluid = (rad > 1) | ((sulcus < rim*.065) & (rad > .74)) | ventricle | medial
    nuclei = ((np.abs(a)-19)/9)**2 + ((b-2)/23)**2 + (c/14)**2 < 1
    tissue = np.where(fluid, 2, np.where(cortex | nuclei, 1, 0))
    lesion = np.sqrt(((a-32)/27)**2 + ((b-21)/32)**2 + ((c-9)/24)**2)
    lesion += texture(12) * .12 + texture(5) * .035
    enhancing = np.sqrt(((a-33)/19)**2 + ((b-19)/21)**2 + ((c-8)/16)**2)
    enhancing += texture(8) * .095
    mask = np.zeros(shape, np.uint8)
    mask[(lesion < 1) & brain] = 2
    mask[(enhancing < 1) & brain] = 3
    mask[(enhancing + .13*texture(6) < .68) & brain] = 1
    tissue[mask > 0] = mask[mask > 0] + 2
    shading = texture(13) * 7 + texture(4) * 6
    images = {}
    for channel, palette in (
        ('t1', [165, 112, 30, 45, 90, 137]), ('t1ce', [168, 109, 25, 42, 91, 241]),
        ('t2', [104, 151, 234, 213, 184, 155]), ('flair', [102, 141, 21, 54, 207, 179]),
    ):
        intensity = np.take(np.array(palette, dtype='f'), tissue)
        smoothed = ndi.gaussian_filter(intensity + shading, .62)
        smoothed += rng.standard_normal(shape, dtype=np.float32) * 5
        images[channel] = np.where(brain, smoothed.clip(1, 255), 0).astype(np.uint8)
    affine = np.diag([-1., -1., 1., 1.])
    affine[:3, 3] = [92, 108, -76]
    return dict(images=images, mask=mask, affine=affine,
                features=extract_volumes(mask, affine, spatial_unit='mm'),
                provenance={'source': 'Synthetic phantom · seed 42'}, warnings=[])
