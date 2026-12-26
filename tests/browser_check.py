"""Run with python tests/browser_check.py. Only generated images, no network."""
import gzip
from pathlib import Path
import tempfile
import nibabel as nib
import numpy as np
from playwright.sync_api import sync_playwright

DOCS = Path(__file__).resolve().parents[1] / "docs"
BASE = "https://neuroslice.invalid/"


def serve(route):
    request = route.request
    name = request.url.removeprefix(BASE) or "index.html"
    if request.method != "GET" or "/" in name or not (DOCS / name).is_file():
        raise RuntimeError("Unexpected network request")
    route.fulfill(path=DOCS / name)


def generated(key, i):
    v = np.zeros((240, 240, 155), dtype=np.uint8)
    if key == "mask":
        v[85:105, 120:140, 50:70] = 2
        v[88:100, 125:133, 55:64] = 4
    else:
        v[20:210, 40:180, 30:100] = np.arange(190, dtype="u1")[:, None, None]
        v[60+i:85+i, 63:95, 51:61] = 234
    affine = np.diag([-1., -1., 1., 1.])
    affine[1, 3] = 239
    image = nib.Nifti1Image(v, affine)
    image.header.set_xyzt_units("mm")
    return image, dict(name=key+".nii.gz", mimeType="application/gzip",
                       buffer=gzip.compress(image.to_bytes(), compresslevel=1))


def check(pw, out):
    browser = pw.chromium.launch(args=["--disable-gpu"])
    page = browser.new_page(viewport={"width": 1380, "height": 870}, offline=True, service_workers="block")
    page.route("**/*", serve)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.set_default_timeout(12000)
    loc = page.locator
    page.goto(BASE)
    assert loc("#macro").inner_text() == "84.18%"
    page.screenshot(path=out/"home.png")
    loc(".sequence button").last.click()
    loc(".depth input").press("ArrowLeft")
    assert loc("#plane").inner_text() == "081"
    loc("#cohort").select_option("batch")
    assert loc("#macro").inner_text() == "82.37%"
    loc("#cohort").select_option("app")
    assert loc("#macro").inner_text() == "82.42%"
    for width in [360, 768, 1024]:
        page.set_viewport_size({"width": width, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
    page.set_viewport_size({"width": 1380, "height": 870})
    loc('a[href="./viewer.html#compare"]').click()
    loc("#comparison").wait_for()
    assert loc("#wt").inner_text() == "90.88"
    page.screenshot(path=out/"compare.png", full_page=True)
    loc("#region").select_option("2")
    loc("#jump").click()
    loc('[data-layer="reference"]').click()
    loc('[data-layer="errors"]').click()
    loc("#guide").click()
    loc("#details .close").click()
    loc("#contrast").press("ArrowRight")
    assert loc("#contrastValue").inner_text() == "101%"
    loc("#reset").click()
    loc('[data-channel="3"]').click()
    loc("#toggle").click()
    loc("#toggle").click()
    model = loc("#model canvas")
    before = model.evaluate("c=>c.toDataURL()")
    model.hover()
    page.mouse.down()
    page.mouse.move(640, 480, steps=3)
    page.mouse.up()
    assert before != model.evaluate("c=>c.toDataURL()")
    loc('button[aria-label="Expand Axial"]').click()
    loc("#export").click()
    for button, filename in [("pdf", "report.pdf"), ("htmlReport", "report.html"), ("saveMask", "demo.nii.gz")]:
        with page.expect_download() as event:
            loc("#"+button).click()
        event.value.save_as(out/filename)
    assert (out/"report.html").read_text().count("data:image/png") == 3
    assert (out/"report.pdf").read_bytes().startswith(b"%PDF-")
    assert nib.load(out/"demo.nii.gz").shape == (184, 216, 152)
    loc("#downloads .close").click()
    loc('button[aria-label="Restore Axial"]').click()
    page.set_viewport_size({"width": 375, "height": 844})
    page.screenshot(path=out/"mobile.png", full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    loc("#open").click()
    for i, key in enumerate(("t1", "t1ce", "t2", "flair", "mask")):
        image, file = generated(key, i)
        loc("input[name="+key+"]").set_input_files(file)
    loc("input[name=authorized]").check()
    loc("#files button").click()
    loc("#upload").wait_for(state="hidden")
    assert loc("#wt").inner_text() == "8.00" and loc("#et").inner_text() == "0.86 mL"
    assert not loc("#comparison").is_visible()
    loc("#compare").click()
    loc("#refFile").set_input_files(dict(name="bad.nii", mimeType="application/octet-stream", buffer=b"bad"))
    loc("#refCheck").check()
    loc("#referenceForm button").click()
    loc("#refStatus").get_by_text("Choose a little-endian", exact=False).wait_for()
    loc("#refFile").set_input_files(file)
    loc("#refCheck").check()
    loc("#referenceForm button").click()
    loc("#reference").wait_for(state="hidden")
    assert "100.0%" in loc("#compareStats").inner_text()
    assert loc("#jump").is_disabled()
    loc("#export").click()
    with page.expect_download() as event:
        loc("#saveMask").click()
    event.value.save_as(out/"mask.nii.gz")
    result = nib.load(out/"mask.nii.gz")
    np.testing.assert_array_equal(result.get_fdata(), image.get_fdata())
    for matrix in (result.get_qform(), result.get_sform()):
        np.testing.assert_allclose(matrix, image.affine)
    assert not errors, errors
    browser.close()
    print("Offline viewer, downloads and mask round trip passed.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as playwright:
        check(playwright, Path(temp))
