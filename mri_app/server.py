"""NeuroSlice MRI local viewer. Run with python -m mri_app.server."""
from functools import lru_cache
import gzip
import io
import json
import os
from threading import Lock

import numpy as np
from flask import Flask, Request, Response, abort, request
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

from mri_app.phantom import study

CHANNELS = ('t1', 't1ce', 't2', 'flair')
PORT = 8765
job_lock = Lock()


class MemoryRequest(Request):
    def _get_file_stream(self, *args, **kwargs):
        return io.BytesIO()


app = Flask(__name__, static_folder="../docs", static_url_path="/assets")
app.request_class = MemoryRequest
app.config.update(MAX_CONTENT_LENGTH=200 * 1024**2, MAX_FORM_PARTS=5)


@app.before_request
def local_only():
    if request.host not in {f'127.0.0.1:{PORT}', f'localhost:{PORT}'}:
        abort(403)
    if request.method == 'POST' and request.headers.get('Origin') != request.host_url.rstrip('/'):
        abort(403)


@app.after_request
def headers(response):
    response.headers.update({
        'Content-Security-Policy': "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; frame-ancestors 'none'; object-src 'none'",
        'Cache-Control': 'no-store',
        'X-Content-Type-Options': 'nosniff',
        'Referrer-Policy': 'no-referrer',
    })
    return response


@app.get('/')
@app.get('/index.html')
@app.get('/viewer.html')
def index():
    name = 'viewer.html' if request.path == '/viewer.html' else 'index.html'
    with app.open_resource("../docs/" + name) as stream:
        page = stream.read().decode("utf-8")
    return page.replace('data-mode="browser"', 'data-mode="local"')


@app.get('/<name>')
def asset(name):
    if name not in {"app.js", "surface.js", "study.js", "style.css", "home.css", "home.js",
                     "analysis.js", "reports.js", "preview.webp", "viewer.html", "index.html"}:
        abort(404)
    return app.send_static_file(name)


def encode(result, demo):
    """Frame JSON metadata and five LPS arrays followed by indexed surfaces."""
    mask = result['mask']
    fg = mask > 0
    if fg.any():
        centre = np.asarray(ndi.center_of_mass(fg))
        if not fg[tuple(np.rint(centre).astype(int))]:
            voxels = np.argwhere(fg)
            centre = voxels[np.argmin(np.sum((voxels - centre)**2, axis=1))]
        centre = np.rint(centre).astype(int)
    else:
        centre = np.array(mask.shape) // 2
    voxel_ml = result['features']['voxel_ml']
    sensitivity = result.get("sensitivity")
    if demo:
        support = np.logical_or.reduce([image > 0 for image in result["images"].values()])
        sensitivity = {"eroded_wt_ml": ndi.binary_erosion(fg).sum() * voxel_ml,
                       "dilated_wt_ml": (ndi.binary_dilation(fg) & support).sum() * voxel_ml}
    metadata = dict(demo=demo, shape=mask.shape, centre=centre.tolist(),
                    affine=result['affine'].tolist(), features=result['features'],
                    provenance=result['provenance'], warnings=result.get('warnings', []),
                    surfaces=[], contracted=sensitivity["eroded_wt_ml"],
                    expanded=sensitivity["dilated_wt_ml"])
    chunks = [result['images'][key].tobytes() for key in CHANNELS] + [mask.tobytes()]
    # Bound render memory even for fragmented predictions. Measurements use the raw grid.
    for label in (1, 2, 3):
        region = mask == label
        if not region.any():
            continue
        surface = np.pad(region, 1)
        boundary = region & ~ndi.binary_erosion(region)
        if boundary.sum() > 120_000:
            metadata["warnings"].append("Surface omitted for a highly fragmented region. Review slices.")
            continue
        vertices, faces, normals, _ = marching_cubes(surface, .5)
        metadata['surfaces'].append(dict(label=label, vertices=len(vertices), faces=len(faces)))
        chunks.extend([(vertices-1).astype('<f4').tobytes(), faces.astype('<u4').tobytes(), normals.astype('<f4').tobytes()])
    header = json.dumps(metadata, allow_nan=False).encode()
    return len(header).to_bytes(4, 'little') + header + b''.join(chunks)


def binary(data):
    return Response(data, mimetype='application/octet-stream', headers={'Content-Encoding': 'gzip'})


@lru_cache(maxsize=1)
def demo_bytes():
    return gzip.compress(encode(study(), True), compresslevel=1)


@app.get('/api/demo')
def demo():
    return binary(demo_bytes())


@app.post('/api/segment')
def segment_upload():
    if not job_lock.acquire(blocking=False):
        return {'error': 'A segmentation is in progress. Try again after it finishes.'}, 409
    try:
        if request.form.get('authorized') != 'yes':
            return {'error': 'Confirm the research input requirements first.'}, 400
        if set(request.files) != set(CHANNELS) or any(len(request.files.getlist(c)) != 1 for c in CHANNELS):
            return {'error': 'Select one NIfTI file for each channel.'}, 400
        from inference.research_viewer import segment
        try:
            result = segment({c: request.files[c].read() for c in CHANNELS})
        except ValueError:
            return {'error': 'Invalid input. Check NIfTI format, four distinct channels, brain support and the LPS atlas grid.'}, 422
        return binary(gzip.compress(encode(result, False), compresslevel=1))
    except RuntimeError:
        return {'error': 'Segmentation failed. Check the local model installation and available memory.'}, 503
    finally:
        job_lock.release()


if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    demo_bytes()
    app.run(host='127.0.0.1', port=PORT, debug=False, use_reloader=False)
