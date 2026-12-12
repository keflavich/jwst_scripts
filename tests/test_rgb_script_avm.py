"""The AVM the RGB scripts embed must describe the PNG as `save_rgb` writes it.

`faithful_avm` describes the input array.  With save_rgb's default
transpose=ROTATE_180 the PNG then places every pixel 180 degrees away on the
sky, which is how several GC HiPS layers were published upside down.
"""
import ast
import importlib
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image

pytest.importorskip("pyavm")
parse_input_data = pytest.importorskip("reproject.utils").parse_input_data

# the package attribute `jwst_rgb.save_rgb` is the function, not the module
saver = importlib.import_module("jwst_rgb.save_rgb")

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

# fixed separately, in https://github.com/keflavich/jwst_scripts/pull/65
FIXED_ELSEWHERE = {"sgrc_niriss_rgb_images.py"}

# scripts whose save_rgb transpose depends on the target grid
PER_GRID_TRANSPOSE = ["gc2211_rgb_images.py", "sickle_rgb_images.py",
                      "w51_rgb_images.py", "w51_rgb_images_slurmjobs.py"]


def calls(path, name):
    tree = ast.parse(path.read_text())
    return [node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", getattr(node.func, "attr", None)) == name]


def grid_header(nx=320, ny=240):
    """Rotated grid with CRPIX well away from the image center."""
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [266.5, -28.7]
    wcs.wcs.crpix = [199.4, 128.4]
    t = np.radians(73.0)
    wcs.wcs.cd = 0.031 / 3600.0 * np.array([[-np.cos(t), np.sin(t)],
                                            [np.sin(t), np.cos(t)]])
    header = wcs.to_header()
    header["NAXIS"] = 2
    header["NAXIS1"] = nx
    header["NAXIS2"] = ny
    return header


@pytest.mark.parametrize("transpose", [Image.ROTATE_180, None])
def test_saved_png_keeps_sky_positions(tmp_path, transpose):
    header = grid_header()
    ny, nx = header["NAXIS2"], header["NAXIS1"]
    img = np.full((ny, nx, 3), 0.1)
    img[40:45, 60:65] = 1.0  # centered on (x, y) = (62, 42)
    png = str(tmp_path / "frame.png")

    saver.save_rgb(img, png, avm=saver.avm_for_saved_header(header, transpose=transpose),
                   transpose=transpose, hips=False)

    data, wcs = parse_input_data(png)
    y, x = np.nonzero(np.asarray(data)[0] > 200)
    assert y.size
    found = wcs.celestial.pixel_to_world(x.mean(), y.mean())
    expected = WCS(header).pixel_to_world(62, 42)
    assert found.separation(expected).arcsec < 0.05


def test_no_script_passes_an_input_array_avm_to_save_rgb():
    offenders = [path.name for path in sorted(SCRIPTS.glob("*.py"))
                 if path.name not in FIXED_ELSEWHERE
                 and calls(path, "faithful_avm")
                 and (calls(path, "save_rgb") or calls(path, "_save_rgb"))]
    assert not offenders


@pytest.mark.parametrize("name", PER_GRID_TRANSPOSE)
def test_per_grid_scripts_give_the_avm_their_transpose(name):
    found = calls(SCRIPTS / name, "avm_for_saved_header")
    assert found
    for node in found:
        assert "transpose" in [kw.arg for kw in node.keywords]
