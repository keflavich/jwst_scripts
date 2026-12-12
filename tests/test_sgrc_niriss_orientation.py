"""The NIRISS Sgr C PNGs must put a source where the input mosaic has it.

The script once embedded faithful_avm (the WCS of the input array) in PNGs that
save_rgb writes rotated by 180 degrees, so the published HiPS layer was rotated
180 degrees on the sky.  This runs make_pngs on a synthetic mosaic and reads
each PNG back the way reproject_to_hips does.
"""
import importlib

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import uniform_filter

pytest.importorskip("pyavm")
parse_input_data = pytest.importorskip("reproject.utils").parse_input_data
M = pytest.importorskip("sgrc_niriss_rgb_images")

NY, NX = 120, 160
# bright block well away from the image centre, so a rotation moves it
Y0, X0 = 20, 30
PIXSCALE_ARCSEC = 0.0656


def true_wcs():
    """Same orientation as the real field (PA ~ 92 deg)."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [266.107, -29.366]
    w.wcs.crpix = [(NX + 1) / 2 + 3, (NY + 1) / 2 - 2]
    t = np.radians(92.09)
    w.wcs.cd = PIXSCALE_ARCSEC / 3600 * np.array([[-np.cos(t), np.sin(t)],
                                                  [np.sin(t), np.cos(t)]])
    return w


def write_mosaic(path, wcs):
    """Noise plus a bright block centered on the true_wcs pixel (X0, Y0)."""
    x, y = wcs.world_to_pixel(true_wcs().pixel_to_world(X0, Y0))
    x, y = int(np.round(x)), int(np.round(y))
    data = 1 + np.random.default_rng(5).random((NY, NX))
    data[y - 4:y + 5, x - 4:x + 5] = 100
    fits.HDUList([fits.PrimaryHDU(),
                  fits.ImageHDU(data, header=wcs.to_header(), name="SCI")]
                 ).writeto(path)


# (dx, dy) of each filter's grid relative to F480M, in pixels
@pytest.mark.parametrize("offsets", [
    {},
    {"f200w": (6, -4), "f356w": (-3, 5), "f158m": (4, 3)},
], ids=["common-grid", "offset-grids"])
def test_source_lands_at_its_sky_position(tmp_path, monkeypatch, offsets):
    wcs = true_wcs()

    files = {}
    for filtername in M.image_filenames:
        path = tmp_path / f"{filtername}.fits"
        shifted = wcs.deepcopy()
        shifted.wcs.crpix = wcs.wcs.crpix + offsets.get(filtername, (0, 0))
        write_mosaic(path, shifted)
        files[filtername] = str(path)
    monkeypatch.setattr(M, "image_filenames", files)
    # import_module: the package attribute `jwst_rgb.save_rgb` is the function
    saver = importlib.import_module("jwst_rgb.save_rgb")
    monkeypatch.setattr(saver, "reproject_to_hips", lambda *args, **kwargs: None)

    M.make_pngs(png_path=str(tmp_path / "pngs"))

    pngs = sorted((tmp_path / "pngs").glob("*.png"))
    # 2 RGB combinations and 4 single filters, 2 stretches each
    assert len(pngs) == 12
    want = wcs.pixel_to_world(X0, Y0)
    for png in pngs:
        image, wcs_read = parse_input_data(str(png))
        for channel in range(3):
            smooth = uniform_filter(np.asarray(image[channel], dtype=float), 9)
            j, i = np.unravel_index(np.argmax(smooth), smooth.shape)
            separation = wcs_read.pixel_to_world(i, j).separation(want).arcsec
            assert separation < PIXSCALE_ARCSEC, (png.name, channel, separation)
