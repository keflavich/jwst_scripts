#!/usr/bin/env python
"""RGB images and a HiPS mosaic for JWST program 10678 (GC Treasury).

Program 10678, "The JWST/NIRCam Legacy Survey of the Galactic Center", tiles
139 NIRCam pointings over l = -0.57 .. +0.71, b = -0.14 .. +0.58.  Data land in
/orange/adamginsburg/jwst/gc-treasury/<FILTER>/pipeline/ and this script builds
one RGB per observation plus a HiPS, then coadds every observation's HiPS into a
single growing mosaic for the pipeline monitor's sky view.

Two filters, three channels
---------------------------
10678 observes F212N (SW) and F480M (LW) only, so there is no third colour.  The
repo convention for a two-filter field is R = long, G = mean, B = short (as in
GC2211_o028_RGB_277-mean-150), which keeps stars neutral and lets the F212N /
F480M colour difference carry the hue.

Orientation
-----------
save_rgb applies transpose=ROTATE_180 and embeds the AVM **as-is**;
reproject_to_hips flips the PNG internally to match the FITS-convention WCS, so
a raw AVM.from_header is what yields correctly-oriented tiles.  Pre-flipping
double-flips.  --avm rot180 exists only to re-test that empirically; the default
is the documented path, and every build is checked by correlating the served
tiles against the source FITS rather than trusted.

Usage
-----
  gc_treasury_rgb_images.py --list               # what data exists right now
  gc_treasury_rgb_images.py --obs o135           # build one observation
  gc_treasury_rgb_images.py --all                # every observation with i2d
  gc_treasury_rgb_images.py --coadd              # rebuild the combined mosaic
  gc_treasury_rgb_images.py --mono f212n --obs o105   # one star-subtracted
                                                      # single-filter layer
  gc_treasury_rgb_images.py --residual --mask-satstar-cores --obs o105
                                                 # opt-in: F212N and F480M
                                                 # satstar cores hidden in the
                                                 # RENDERED layer
"""
import argparse
import contextlib
import glob
import os
import re
import shutil
import subprocess
import sys

import numpy as np
from jwst_rgb.hips_naming import properties_for

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE = "/orange/adamginsburg/jwst/gc-treasury"
OUTDIR = f"{BASE}/pngs"
# Per-observation consolidated satstar catalogues, read only by the opt-in
# --mask-satstar-cores display mask (jwst_rgb.satstar_mask).
SATSTAR_CATALOG_DIR = f"{BASE}/catalogs"
# The filters the display mask takes: the ones jwst_rgb.satstar_mask knows the
# detector pixel scale of (a catalogue's sat_area is counted in those pixels).
SATMASK_FILTERS = ("f212n", "f480m")
# Stage 3 products delivered by MAST, as opposed to the local image3 re-run.
# They sit outside {BASE}/{FILT}/pipeline and are named differently, so they are
# picked up separately -- see the MAST block at the end of find_i2d.
MAST_L3 = f"{BASE}/mastDownload/JWST"
WEB = "/orange/adamginsburg/repos/avm_images"
FILTERS = ["f480m", "f212n"]          # long first
COADD_NAME = "jwst_gc_treasury_hips"
TARGET_FILTER = "f212n"               # finer grid; F480M is reprojected onto it
SETTLE_SECONDS = 900                  # a mosaic must be untouched this long to be built from

# 10678 also runs a MIRI parallel.  It points several arcmin off the NIRCam
# prime, so it is a separate FIELD rather than a third colour channel, and it
# gets its own monochrome layer and its own coadd -- the same treatment the CMZ
# release gives MIRI (jwst_nir_hips vs jwst_miri_hips).
MIRI_FILTER = "f770w"
MIRI_COADD_NAME = "jwst_gc_treasury_miri_hips"
# Two MIRI mosaics are produced from the same tiles: one rendered tile-by-tile
# on its own percentiles, one with the overlap-derived background match and a
# single shared stretch applied.  They are kept side by side so the effect of
# the matching can be judged on the sky rather than argued about.
MIRI_BGMATCH_COADD_NAME = "jwst_gc_treasury_miri_bgmatch_hips"
# The star-subtracted MIRI mosaic.  Plain only: the background match is solved
# on the images.
MIRI_RESIDUAL_COADD_NAME = "jwst_gc_treasury_miri_residual_hips"
# Star-subtracted NIRCam filters rendered one at a time in grey, so each band's
# extended emission can be looked at without the other band's colour on top.
# F770W is not listed: its residual layer is already monochrome.
MONO_FILTERS = ("f212n", "f480m")

# How far the served tiles may sit from the source FITS before check_orientation
# calls it a failure.  The HiPS grid is ~0.02"/px at order 14 and reprojection
# adds well under a tenth of an arcsec, so anything past this is a WCS error,
# not resampling noise.
ASTROMETRY_TOL_ARCSEC = 0.3


def _is_exposure_level(basename):
    """True for an image2 per-exposure i2d, false for a stage 3 mosaic.

    image2 writes one i2d per DETECTOR per exposure, e.g.
    jw10678135001_02101_00001_nrca1_i2d.fits (NIRCam) or
    jw10678135001_02201_00006_mirimage_i2d.fits (MIRI) -- a single chip, not a
    mosaic.  Stage 3 writes jw10678-o135_t001_nircam_..._i2d.fits.  Building an
    RGB from the exposure-level products would mean re-doing image3 (outlier
    rejection, skymatch, resample) by hand and badly, so they are counted and
    reported but never built from.
    """
    return re.search(r"_\d{5}_\d{5}_(nrc[ab](long|[1-4])|mirimage)_i2d\.fits$",
                     basename) is not None


# Only the canonical stage 3 products are real mosaics.  The pipeline also
# writes a pile of derived files ending in _i2d.fits into the same directory --
# daophot catalogue models, residuals, smoothed backgrounds, star-subtracted
# (resbgsub) variants -- and a name-agnostic glob picks whichever sorts last.
# That is not hypothetical: it silently fed a daophot MODEL image to the MIRI
# builder for o134 and o135, which is what produced a +64.94 background step
# between o133 and o134 where the real difference is +2.67.  A whitelist is used
# rather than a blacklist so a new suffix cannot reintroduce the bug.
CANONICAL_I2D = re.compile(
    r"^jw\d+-o\d+_t001_"
    r"(nircam_clear-[a-z0-9]+-(merged|nrca|nrcb)|miri_[a-z0-9]+)"
    r"_i2d\.fits$")

# MAST writes the same kind of product under a different name: the target token
# is the observation (t116, not t001) and NIRCam carries no module suffix.  Kept
# as its own whitelist so the local pattern stays exactly as strict as it was.
MAST_I2D = re.compile(
    r"^jw\d+-o\d+_t\d+_"
    r"(nircam_clear-[a-z0-9]+|miri_[a-z0-9]+)"
    r"_i2d\.fits$")

# Star-subtracted ("residual") flavour: the same layers built from the DAOPHOT
# residual mosaic each cataloguing stage writes beside the image, so the sky
# shows the diffuse emission and extinction with the point sources removed.
# The chain writes one per stage and keeps them all.  Only the chain's LAST
# residual stage is used: resbgsub_m7 (the cross-band merge) for NIRCam, and
# resbgsub_m6 for MIRI, whose chain has no m7.  Taking whatever stage is
# present would rebuild a tile at every stage it passes, and plan_coadd turns
# every changed layer into a full coadd rebuild -- with half the tiles mid-chain
# that is a rebuild per tick.  The early stages also subtract worse: on o105 the
# fraction of F480M pixels below -5 sigma is 16.4e-3 at m4 and 5.2e-3 at m7.
RESIDUAL_STAGES = ("m2", "m3", "m4", "resbgsub_m5", "resbgsub_m6",
                   "resbgsub_m7")
RESIDUAL_FINAL_STAGE = {"nircam": "resbgsub_m7", "miri": "resbgsub_m6"}
# A PSF-model qualifier can sit between the background token and the stage:
# runs with the hybrid ePSF write ..._resbgsub_hybpsf_m7_..., and the earlier
# STPSF runs of the same tile, ..._resbgsub_m7_..., stay beside them.  Without
# the optional group the hybrid-PSF residuals never matched, and every tile
# was built from whichever older STPSF residual was left on disk.
RESIDUAL_I2D = re.compile(
    r"^jw\d+-(o\d+)_t001_"
    r"(?:nircam_clear-[a-z0-9]+-(merged|nrca|nrcb)|miri_clear-[a-z0-9]+-mirimage)"
    r"_(resbgsub_)?(?:[a-z]+psf_)?(m[2-7])"
    r"_daophot_basic_mergedcat_residual_i2d\.fits$")


def find_residual_i2d(filt, final_only=True):
    """Latest-stage residual mosaic per observation, keyed like find_i2d.

    With `final_only` (the default, and what every build uses) an observation
    whose chain has not yet written its final residual stage is left out; see
    RESIDUAL_FINAL_STAGE.  `final_only=False` is for reporting what is waiting.

    Keyed by the filename's observation token, not OBSERVTN: the residuals are
    written by the cataloguing chain, one file per stage, and opening every
    stage of every tile to read a header each tick would cost more than the
    rest of the inventory.  The token and the header agree for stage 3
    products, which these are derived from.

    A -merged residual supersedes the per-module ones, as in find_i2d.
    """
    best = {}
    for p in glob.glob(f"{BASE}/{filt.upper()}/pipeline/*_residual_i2d.fits"):
        m = RESIDUAL_I2D.match(os.path.basename(p))
        if not m:
            continue
        obs, mod, bgsub, mstage = m.groups()
        stage = (bgsub or "") + mstage
        if stage not in RESIDUAL_STAGES:
            continue
        key = f"{obs}_{mod}" if mod in ("nrca", "nrcb") else obs
        rank = RESIDUAL_STAGES.index(stage)
        inst = "nircam" if mod else "miri"
        if final_only and rank < RESIDUAL_STAGES.index(RESIDUAL_FINAL_STAGE[inst]):
            continue
        if key in best and rank < best[key][0]:
            continue
        # Two residuals at the same stage are two runs of the chain (e.g. the
        # STPSF and hybrid-PSF runs); the newer one is the current catalogue.
        mtime = source_mtime(p)
        if mtime is None:
            continue
        if key not in best or rank > best[key][0] or mtime > best[key][1]:
            best[key] = (rank, mtime, p)
    out = {k: p for k, (_, _, p) in best.items()}
    for key in [k for k in out if "_nrc" not in k]:
        for mod in ("nrca", "nrcb"):
            out.pop(f"{key}_{mod}", None)
    return out


def residual_suffix(residual, satmask=False):
    """"_residual" for the star-subtracted layers.

    "_residual_satmask" for the opt-in flavour whose saturated-star cores (F212N
    and F480M) are hidden for display (--mask-satstar-cores).  It is a name of
    its own so that no glob, coadd or needs_build of an existing flavour can pick
    it up (see layer_tail), and the un-masked layers keep every name they have.
    """
    if satmask and not residual:
        raise ValueError("satmask is an option of the residual layers only")
    if not residual:
        return ""
    return "_residual_satmask" if satmask else "_residual"


def source_mtime(path):
    """``os.path.getmtime(path)``, or ``None`` if the file is no longer there.

    Every mosaic path this script stats came out of a glob -- `find_i2d` for
    MIRI, `inventory()` for the per-filter NIRCam maps -- so by the time it is
    stat'd the file has already been observed to exist.  What it has NOT been
    observed to do is stay: the astrometry checkpoint renames a merged i2d to
    ``*_im0_badastrom.fits`` when it corrects a tile, and a rename landing
    between the glob and the stat leaves a live path in hand pointing at
    nothing.  `os.path.getmtime` then raises `FileNotFoundError` out of a
    predicate and the whole hourly tick dies on one regenerating tile:

        File "gc_treasury_rgb_images.py", line 992, in needs_build
          if src and time.time() - os.path.getmtime(src) < SETTLE_SECONDS:
        FileNotFoundError: [Errno 2] No such file or directory:
          '.../jw10678-o111_t001_nircam_clear-f212n-merged_i2d.fits'

    (2026-09-18 02:59:43, while o111 was being regenerated.)

    An `os.path.exists` guard does not help, because the path is in the
    inventory precisely by having existed when the inventory was taken; a tile
    ALREADY stale-tagged at that moment does not appear in `inv` at all and is
    skipped cleanly today.  The window is the one between the two, so the fix
    is to stat once and handle the absence.

    This matters more the denser the renames get.  One or two tiles a night
    makes it an intermittent crash; applying a bulk astrometric correction
    across ~28 tile-filter pairs at once (jwst-gc-pipeline#921) would stale-tag
    that many mosaics in a burst and keep the rebuild down until the
    regenerations finish.

    Returning ``None`` rather than swallowing the condition is deliberate: the
    callers turn it into a VANISHED verdict that the tick PRINTS, so a tile
    that quietly stops being rebuilt stays visible in the log.  A bare ``pass``
    here would trade a loud failure for a silent one, which is the worse
    bargain for something whose job is to notice staleness.

    WHAT THIS DOES NOT DO.  It does not close the race, and a path it has just
    returned an mtime for is not thereby safe to use: the file can still go
    away between this call and the build that reads it.  The guarantee is only
    that the TICK SURVIVES -- that a rename cannot kill a predicate and take
    the other thirty tiles down with it.  A vanish inside the build itself
    fails that one observation, which `cmd_auto` already catches and reports as
    a FAILED entry.  Do not read a non-None return as "this file exists now".
    """
    try:
        return os.path.getmtime(path)
    except FileNotFoundError:
        return None


def find_i2d(filt, exposure_level=False):
    """i2d products for one filter, keyed by observation token (o135, ...).

    The observation comes from the OBSERVTN header keyword rather than from the
    filename, because the two stages name files differently (jw10678135001_...
    for image2, jw10678-o135_... for stage 3) and the header is the same in both.
    """
    from astropy.io import fits
    out = {}
    for p in glob.glob(f"{BASE}/{filt.upper()}/pipeline/**/*_i2d.fits",
                       recursive=True):
        b = os.path.basename(p)
        if _is_exposure_level(b) != exposure_level:
            continue
        if not exposure_level and not CANONICAL_I2D.match(b):
            continue
        try:
            obs = fits.getheader(p).get("OBSERVTN")
        except OSError:                       # still being written
            continue
        if not obs:
            continue
        key = f"o{int(obs):03d}"
        if exposure_level:
            out.setdefault(key, []).append(p)
            continue
        # Stage 3 emits one mosaic per MODULE: ..._clear-f480m-nrca_i2d.fits.
        # NIRCam modules A and B look at separate, non-overlapping sky, so each
        # is its own field (the same treatment crowded_l3 gets) rather than two
        # halves of one image.  A -merged product, if one appears, supersedes.
        mod = re.search(r"-(nrc[ab])_i2d\.fits$", b)
        if mod:
            key = f"{key}_{mod.group(1)}"
        if key in out and "merged" in os.path.basename(out[key]) \
                and "merged" not in b:
            continue
        out[key] = p
    if not exposure_level:
        # A -merged mosaic covers the same sky as its -nrca and -nrcb halves.
        # Keeping all three would build three RGBs of one pointing and paint
        # them over each other in the coadd, so merged supersedes the modules.
        merged = [k for k, v in out.items()
                  if "_nrc" not in k and "merged" in os.path.basename(v)]
        for key in merged:
            for mod in ("nrca", "nrcb"):
                out.pop(f"{key}_{mod}", None)
        # Fall back to the MAST stage 3 mosaic for any observation the local
        # image3 run has not produced.  Without this, an observation that has
        # been delivered but not locally re-reduced is invisible: no RGB is
        # built for it, and cmd_coadd retires any layer built for it by hand.
        # A local mosaic always wins, so this only ever fills gaps.
        prod = (f"miri_{filt.lower()}" if filt.lower() == MIRI_FILTER
                else f"nircam_clear-{filt.lower()}")
        for p in sorted(glob.glob(f"{MAST_L3}/jw*-o*_t*_{prod}/*_i2d.fits")):
            if not MAST_I2D.match(os.path.basename(p)):
                continue
            m = re.search(r"-(o\d+)_t\d+_", os.path.basename(p))
            if not m or m.group(1) in out:
                continue
            out[m.group(1)] = p
    return out


def inventory(residual=False):
    find = find_residual_i2d if residual else find_i2d
    inv = {f: find(f) for f in FILTERS}
    obs = sorted(set().union(*[set(v) for v in inv.values()]) if inv else [])
    return inv, obs


def cmd_list():
    inv, obs = inventory()
    print(f"{BASE}")
    for f in FILTERS:
        n_uncal = len(glob.glob(f"{BASE}/{f.upper()}/pipeline/**/*_uncal.fits",
                                recursive=True))
        n_rate = len(glob.glob(f"{BASE}/{f.upper()}/pipeline/**/*_rate.fits",
                               recursive=True))
        n_cal = len(glob.glob(f"{BASE}/{f.upper()}/pipeline/**/*_cal.fits",
                              recursive=True))
        n_exp = sum(len(v) for v in find_i2d(f, exposure_level=True).values())
        print(f"  {f.upper():7s} uncal={n_uncal:4d} rate={n_rate:4d} "
              f"cal={n_cal:4d} exp_i2d={n_exp:4d} mosaic_i2d={len(inv[f]):3d}")
    if not obs:
        print("\n  no stage 3 MOSAICS yet.  exp_i2d counts single-detector image2"
              "\n  products (2058x2058 chips); an RGB needs the stage 3 mosaic.")
        return 1
    print(f"\n  observations with i2d: {', '.join(obs)}")
    ready = [o for o in obs if all(o in inv[f] for f in FILTERS)]
    print(f"  complete in all {len(FILTERS)} filters: "
          f"{', '.join(ready) if ready else 'none'}")
    for o in ready:
        for f in FILTERS:
            print(f"    {o} {f.upper():7s} {inv[f][o]}")
    # The background-matched flavours wait on a solve that no tick runs, so
    # say which fields each one's table leaves out.  Caught narrowly and
    # reported rather than raised: the cron reads a non-zero --list as "--list
    # FAILED; not submitting", and a bad match table must not stop every
    # other flavour from building.
    try:
        lines = _match_status_lines(inv)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        lines = [f"\n  (could not report the background-matched flavours: "
                 f"{type(exc).__name__}: {exc})"]
    for ln in lines:
        print(ln)
    return 0


def _match_status_lines(image_inv):
    """--list lines for each background-matched NIRCam flavour.

    Names the flavour's own match table and whether it is on disk, then
    groups every field complete in both filters by its needs_build verdict --
    NOMATCH for each field the table does not cover.  NOMATCH is split by
    what the table lacks (_nomatch_label), so a field with an offset in one
    filter only is told apart from one the table never saw.
    """
    out = []
    invs = {False: image_inv}
    for residual, stretch in nircam_flavours():
        table = stretch_match(stretch, residual)
        if not table:
            continue
        if residual not in invs:
            invs[residual] = inventory(residual=residual)[0]
        inv = invs[residual]
        ready = sorted(o for o in set().union(*inv.values())
                       if all(o in inv[f] for f in FILTERS))
        fn = nircam_match_json(table)
        tag = f"residual/{stretch}" if residual else stretch
        out.append(f"\n  {tag}: {os.path.basename(fn)} "
                   f"{'on disk' if os.path.exists(fn) else 'not on disk'}; "
                   f"{len(ready)} field(s) complete in all {len(FILTERS)} "
                   f"filters")
        match = load_nircam_match(table)
        verdicts = {}
        for o in ready:
            why = needs_build(o, inv, stretch=stretch, residual=residual,
                              image_inv=image_inv if residual else None)
            if why == "NOMATCH":
                why = _nomatch_label(o, match)
            verdicts.setdefault(why or "up to date", []).append(o)
        for why, obs in sorted(verdicts.items()):
            out.append(f"    {why} ({len(obs)}): {', '.join(obs)}")
    return out


def _nomatch_label(obs, match):
    """The --list label for a NOMATCH field: which offsets the table lacks.

    "NOMATCH (no F480M offset)" for a field the table covers in the other
    filter only, "NOMATCH (not in the table)" for one it has no offset for
    at all, and the bare verdict when there is no table (the flavour's
    header line already says so) or when `match` covers the field in every
    filter.  The last happens when the table is rewritten after
    _match_status_lines loads `match` and before needs_build reads it.
    Display only; needs_build keeps returning the bare string.
    """
    missing = missing_offsets(obs, match)
    if not match or not missing:
        return "NOMATCH"
    if len(missing) == len(FILTERS):
        return "NOMATCH (not in the table)"
    return f"NOMATCH (no {' or '.join(f.upper() for f in missing)} offset)"


def build_obs(obs, avm_mode="raw", hips=True, stretch="pct",   # DEFAULT_STRETCH
              residual=False, satmask=False):
    """One observation -> RGB png + HiPS, returned as (png, hips_dir).

    `stretch` picks a key from STRETCHES.  One flavour per call rather than a
    loop over all of them, so a new flavour can be built for every field
    without rebuilding -- and risking -- the ones already verified.

    `residual` builds from the star-subtracted mosaics (find_residual_i2d)
    instead of the images, with the RESIDUAL_STRETCHES cuts.  Residual
    bgmatch removes the offsets solved on the residuals
    (nircam_residual_background_match.json) and then applies the residual
    vminmax cuts; it never reads the image table.

    `satmask` (residual only) hides the accepted saturated-star cores of the
    F212N and F480M residuals in the RENDERED layer: a donut or blob at every
    one of them is over- or under-subtraction of the core, and the residual
    FITS has it.  The mask is applied to an in-memory copy of each filter's
    array on its way to the PNG; the residual i2d is never rewritten, because
    it seeds the next cataloguing phase's detection.  The layer carries its own
    name (residual_satmask), so it never replaces an un-masked one.
    """
    check_residual_stretch(stretch, residual)
    if satmask and not residual:
        raise ValueError("satmask masks the star-subtracted mosaics, so it "
                         "needs residual=True")
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.visualization import simple_norm
    from PIL import Image
    from reproject import reproject_interp
    import pyavm
    from jwst_rgb.save_rgb import save_rgb as _save_rgb
    from jwst_rgb.save_rgb import avm_for_saved_png
    Image.MAX_IMAGE_PIXELS = None

    inv, _ = inventory(residual=residual)
    missing = [f for f in FILTERS if obs not in inv[f]]
    if missing:
        raise RuntimeError(f"{obs}: no {'residual ' if residual else ''}"
                           f"i2d for {missing}")

    os.makedirs(OUTDIR, exist_ok=True)
    tgt = fits.open(inv[TARGET_FILTER][obs])
    thdu = next(h for h in tgt if h.data is not None and h.data.ndim == 2)
    twcs = WCS(thdu.header).celestial
    ny, nx = thdu.data.shape
    print(f"{obs}: target grid {nx}x{ny} from {TARGET_FILTER.upper()}", flush=True)

    def native(f, hdu):
        """One filter's mosaic in its own pixels, as a float copy.

        With `satmask` the copy of each SATMASK_FILTERS filter has the
        accepted-satstar cores replaced by local background, BEFORE
        reprojection and before the background offset is removed.  It is a
        copy made here for this PNG; the file on disk is only read.
        """
        arr = hdu.data.astype(float)
        if satmask and f in SATMASK_FILTERS:
            from jwst_rgb.satstar_mask import mask_satstar_cores
            arr, _, info = mask_satstar_cores(
                arr, WCS(hdu.header).celestial, obs, filt=f,
                catalog_dir=SATSTAR_CATALOG_DIR)
            print(f"  {f.upper()} satstar cores masked, display only: "
                  f"{info['n_used']} stars ({info['n_at_cap']} at the radius "
                  f"cap), "
                  f"{100 * info['frac_of_finite']:.2f}% of the finite pixels, "
                  f"{info['n_nan_core_px_filled']} NaN core pixels filled",
                  flush=True)
        return arr

    data = {}
    for f in FILTERS:
        if f == TARGET_FILTER:
            data[f] = native(f, thdu)
            continue
        src = fits.open(inv[f][obs])
        shdu = next(h for h in src if h.data is not None and h.data.ndim == 2)
        print(f"  reprojecting {f.upper()} onto the {TARGET_FILTER.upper()} grid",
              flush=True)
        data[f], _ = reproject_interp(
            (native(f, shdu), WCS(shdu.header).celestial),
            twcs, shape_out=(ny, nx))

    match = None
    table = stretch_match(stretch, residual)
    if table:
        # Each flavour reads its own table and nothing else; see
        # nircam_match_json.
        match = load_nircam_match(table)
        res = " residual" if residual else ""
        cli = f"--nircam-match{' --residual' if residual else ''}"
        if not match:
            raise RuntimeError(f"{obs}: no{res} background match on disk; "
                               f"run {cli} first")
        missing = missing_offsets(obs, match)
        if missing:
            raise RuntimeError(f"{obs}: no{res} background offset for "
                               f"{', '.join(missing)}; re-run {cli}")
        # Subtract BEFORE the green channel is formed: green is the pixelwise
        # mean of the two filters, so correcting it separately afterwards would
        # not be the mean of the corrected pair.
        for f in FILTERS:
            o = match["filters"][f]["offsets"][obs]
            data[f] = data[f] - o
            print(f"  {f.upper()} background offset {o:+.6f} removed",
                  flush=True)

    long_, short_ = data["f480m"], data["f212n"]
    # A pixel that is NaN in one channel but real in the others would otherwise
    # render as a flat false-coloured island; forbid the mixed state outright.
    nan = [np.isnan(long_), np.isnan(short_)]
    bad = np.logical_or.reduce(nan) & ~np.logical_and.reduce(nan)
    if bad.any():
        print(f"  masking {100 * bad.mean():.2f}% NaN-in-some-but-not-all pixels",
              flush=True)
        long_ = np.where(bad, np.nan, long_)
        short_ = np.where(bad, np.nan, short_)
    mid = np.nanmean(np.stack([long_, short_]), axis=0)

    chans = [long_, mid, short_]
    # STRETCHES keys are the flavour names; the entry is the complete
    # simple_norm call -- function and cuts -- applied to the RAW FITS values
    # in MJy/sr --
    # long_/short_ come off the i2d untouched and mid is their pixelwise mean,
    # so vmin/vmax are in MJy/sr as intended.  Residual bgmatch goes down the
    # second branch: its offsets are already removed above, and its entry
    # carries vminmax's cuts, applied exactly as residual vminmax applies them.
    kw = stretch_kwargs(stretch, residual)
    if stretch_cuts_from_match(stretch, residual):
        # Cuts come from the match table, one pair per channel, so a given
        # MJy/sr is one colour across the whole mosaic.  Green is the pixelwise
        # mean of the two filters, so its limits are the mean of theirs: a
        # pixel at both filters' vmin lands exactly at the green vmin.
        cuts = [(match["filters"][FILTERS[0]]["vmin"],
                 match["filters"][FILTERS[0]]["vmax"]),
                (match["green"]["vmin"], match["green"]["vmax"]),
                (match["filters"][FILTERS[1]]["vmin"],
                 match["filters"][FILTERS[1]]["vmax"])]
        scaled = np.stack([np.nan_to_num(
            simple_norm(c, vmin=lo, vmax=hi, **kw)(c))
            for c, (lo, hi) in zip(chans, cuts)], axis=2)
        print(f"  shared cuts R {cuts[0][0]:.4f}..{cuts[0][1]:.4f}  "
              f"G {cuts[1][0]:.4f}..{cuts[1][1]:.4f}  "
              f"B {cuts[2][0]:.4f}..{cuts[2][1]:.4f}", flush=True)
    else:
        scaled = np.stack([np.nan_to_num(
            simple_norm(c, **kw)(c)) for c in chans], axis=2)
        print(f"  stretch '{stretch}': {kw}", flush=True)

    # obs may carry a _nrca/_nrcb module tag
    name = os.path.basename(png_for(obs, stretch=stretch, residual=residual,
                                    satmask=satmask))[:-4]
    png = f"{OUTDIR}/{name}.png"
    # The AVM must describe the PNG as save_rgb writes it, not the input FITS:
    # flip=-1 plus ROTATE_180 leaves the array a FITS reader reconstructs
    # rotated by 180 degrees, so CRPIX has to be reflected on both axes.
    # AVM.from_header(thdu.header) left CRPIX at its FITS value and put every
    # tile |N+1-2*crpix| pixels off (1.26" for o112).
    avm = avm_for_saved_png(twcs, ny, nx, flip=-1, transpose=Image.ROTATE_180)
    if avm_mode == "rot180":
        from apply_cdmatrix_flip import cdmatrix_avm
        avm = cdmatrix_avm(twcs, ny, nx, "rot180")
    _save_rgb(np.clip(scaled, 0, 1), png, avm=avm, transpose=Image.ROTATE_180,
              alpha_only_edges=True, original_data=np.stack(chans, axis=2),
              hips=False)
    print(f"  wrote {png}", flush=True)

    hips_dir = None
    if hips:
        from tqdm import tqdm
        from reproject.hips import reproject_to_hips
        from jwst_rgb.landing_page import patch_hips_dir
        hips_dir = f"{OUTDIR}/{name}_hips"
        if os.path.exists(hips_dir):
            shutil.rmtree(hips_dir)
        reproject_to_hips(png, coord_system_out="galactic", level=None,
                          reproject_function=reproject_interp,
                          output_directory=hips_dir, threads=16,
                          properties=properties_for(hips_dir),
                          progress_bar=tqdm)
        # the CDS landing page reproject writes leaves Aladin Lite's settings
        # control off, and the reticle toggle lives inside it
        patch_hips_dir(hips_dir)
        if not os.path.isdir(os.path.join(hips_dir, "Norder3")):
            raise RuntimeError(f"{obs}: build produced no Norder3")
        print(f"  wrote {hips_dir}", flush=True)
    return png, hips_dir


def check_orientation(hips_dir, src_fits):
    """Correlate served tiles against the source FITS, as-is vs rotated 180.

    A footprint check cannot catch a flip: rot180 about the field centre maps
    the footprint onto itself.  Only content can.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from astropy.io import fits
    from astropy.wcs import WCS
    from reproject import reproject_interp
    from check_hips_astrometry import HipsSampler

    p = {}
    for ln in open(os.path.join(hips_dir, "properties")):
        if "=" in ln:
            k, v = ln.split("=", 1)
            p[k.strip()] = v.strip()
    # 0.5"/px rather than 1": the tolerance below is 0.3", and on a 1" grid
    # even upsample_factor=20 puts the method's floor uncomfortably close to it
    # while resampling a 0.03"/px mosaic.  Same sky coverage, 4x the samples.
    n, scale = 800, 0.5
    gw = WCS(naxis=2)
    gw.wcs.crpix = [n / 2 + 0.5, n / 2 + 0.5]
    gw.wcs.cdelt = [-scale / 3600, scale / 3600]
    gw.wcs.crval = [float(p["hips_initial_ra"]), float(p["hips_initial_dec"])]
    gw.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    yy, xx = np.mgrid[0:n, 0:n]
    got = HipsSampler(hips_dir).sample(
        gw.pixel_to_world(xx.ravel(), yy.ravel())).astype(float).reshape(n, n)
    hdu = next(h for h in fits.open(src_fits)
               if h.data is not None and h.data.ndim == 2)
    ref, _ = reproject_interp((hdu.data.astype(float), WCS(hdu.header).celestial),
                              gw, shape_out=(n, n))

    def prep(a):
        a = np.array(a, float)
        m = np.isfinite(a) & (a > 0)
        if m.sum() < 50:
            return None
        a = np.log10(np.clip(a, np.nanpercentile(a[m], 5), None))
        a = np.where(np.isfinite(a), a, np.nanmedian(a[np.isfinite(a)]))
        a -= a.mean()
        return a / a.std() if a.std() > 0 else None

    A, B = prep(got), prep(ref)
    if A is None or B is None:
        print("  orientation: insufficient overlap to test")
        return None
    r_same, r_flip = float((A * B).mean()), float((A * B[::-1, ::-1]).mean())
    ok = r_same > r_flip
    print(f"  orientation: r_asis={r_same:+.4f} r_rot180={r_flip:+.4f}  "
          f"{'OK' if ok else 'FLIPPED'}", flush=True)

    # Orientation alone is not enough.  A wrong AVM reference pixel shifts the
    # tiles bodily without rotating them, and rot180 still loses that
    # comparison by a mile, so this check passed while every treasury layer sat
    # ~1.3" off.  Measure the translation too.
    try:
        from skimage.registration import phase_cross_correlation
    except ImportError:
        # Returning `ok` here would report the layer fine with the astrometry
        # gate silently skipped, which is the failure this check exists to
        # prevent.  None means "not checked".
        print("  WARNING: scikit-image unavailable; ASTROMETRY GATE SKIPPED -- "
              "the orientation result below does not cover translation")
        return None
    shift, _, _ = phase_cross_correlation(B, A, upsample_factor=20)
    off = float(np.hypot(*shift) * scale)          # gw is `scale` arcsec/px
    flag = "OK" if off <= ASTROMETRY_TOL_ARCSEC else "OFF"
    print(f"  astrometry: served tiles sit {off:.2f}\" from the source FITS "
          f"(tol {ASTROMETRY_TOL_ARCSEC}\")  {flag}", flush=True)
    if off > ASTROMETRY_TOL_ARCSEC:
        print(f"  WARNING: {os.path.basename(hips_dir)} is astrometrically "
              f"off by {off:.2f}\"; check the embedded AVM "
              f"(see avm_for_saved_png)", flush=True)
    return ok and off <= ASTROMETRY_TOL_ARCSEC


# Rendering flavours.  kwargs go to simple_norm and are applied to the RAW
# FITS values in MJy/sr.
#
#   pct      per-image percentiles.  Each tile is stretched on its own data,
#            which is what makes equal sky render as unequal colour across the
#            mosaic -- the seams the bgmatch layer exists to remove.
#   vminmax  one fixed pair of cuts for every image, so a given MJy/sr is the
#            same colour everywhere.  Fixes the stretch half of the seam
#            problem without needing the per-field offsets bgmatch solves for.
#   log      fixed cuts like vminmax, log instead of asinh, and a ceiling 5x
#            higher.  The bright end is where the two differ: asinh at
#            vmax=100 saturates the cluster cores, log to 500 keeps structure
#            in them at the cost of compressing the faint end.
#
# The "stretch" key names the simple_norm function; everything else in the
# entry is that function's cuts.  Values below vmin come back as -1.0
# (simple_norm's `invalid`) and values above vmax above 1.0; the np.clip(0, 1)
# at the call site is what bounds both.
#   bgmatch  cuts and per-field offsets from the measured background match,
#            so equal sky is equal COLOUR as well as equal brightness.  The
#            other three leave each field's level where the pipeline put it;
#            this one ties the levels together first.  Its cuts live in
#            nircam_background_match.json rather than in this table, which is
#            what the "match" key says.
#
# "match" names the table the per-field offsets come from (nircam_match_json).
# An entry that names no vmin/vmax of its own takes its cuts from that table
# too; one that does keeps them.  The residual bgmatch flavour is the second
# kind.  It is defined with RESIDUAL_STRETCHES, because this table holds the
# image flavours and every key in it is built from the images.
STRETCHES = {
    "pct": dict(stretch="asinh", min_percent=1, max_percent=99.5),
    "vminmax": dict(stretch="asinh", vmin=-0.5, vmax=100),
    "log": dict(stretch="log", vmin=-0.5, vmax=500),
    "bgmatch": dict(stretch="asinh", clip=True, match="nircam"),
}

#: Keys in a STRETCHES entry that are ours rather than simple_norm's.
_STRETCH_META = ("match",)


def _stretch_entry(stretch, residual=False):
    """A flavour's STRETCHES entry, or its RESIDUAL_STRETCH_OVERRIDES one."""
    if residual and stretch in RESIDUAL_STRETCH_OVERRIDES:
        return RESIDUAL_STRETCH_OVERRIDES[stretch]
    return STRETCHES[stretch]


def stretch_kwargs(stretch, residual=False):
    """The simple_norm call for a flavour, with our own keys removed."""
    return {k: v for k, v in _stretch_entry(stretch, residual).items()
            if k not in _STRETCH_META}


def stretch_match(stretch, residual=False):
    """Which match table this flavour needs, or None when it needs none."""
    return _stretch_entry(stretch, residual).get("match")


def stretch_cuts_from_match(stretch, residual=False):
    """Does this flavour take its cuts from its match table?

    Only the image bgmatch flavour does: its entry names no vmin/vmax, and
    cmd_nircam_match solves shared cuts for it.  The residual bgmatch entry
    names the residual vminmax cuts itself, and its table holds offsets only.
    """
    return bool(stretch_match(stretch, residual)) and \
        "vmin" not in stretch_kwargs(stretch, residual)
# The flavour that keeps the historical un-suffixed filename.  Changing this
# would rename products that are already published and listed in two viewers,
# so it stays put.
DEFAULT_STRETCH = "pct"

# The flavour that is the primary science product going forward -- what the
# viewers show by default.  Independent of DEFAULT_STRETCH, which is only about
# filenames.
PRIMARY_STRETCH = "vminmax"


# Flavours built from the star-subtracted mosaics.  The cuts are the image
# flavours' own, so a residual layer and its image layer render a given MJy/sr
# as the same colour and can be toggled against each other; the residuals keep
# the diffuse background (o105 resbgsub_m7 median 7.7 MJy/sr in F212N, 12.9 in
# F480M, against 10.1 and 15.8 in the image), so the same cuts suit them.
#
# pct is left out.  Per-image percentiles on a residual are set by the star
# remnants: the negative over-subtraction craters put the 1% floor below the
# sky in F212N and not in F480M, which renders every tile washed out with a
# blue cast (o105, 2026-09-24).
#
# bgmatch is the residual vminmax layer with a per-tile, per-filter offset
# removed first.  Keeping the diffuse background keeps its seams too: the crf
# frames were never sky-matched, so each tile sits on its own sky pedestal --
# up to +-2 MJy/sr apart in F480M and +-1 in F212N -- and residual vminmax
# shows the differences as tile-edged steps.  It differs from the image
# bgmatch flavour in two ways:
#
#   * The offsets are solved on the RESIDUAL mosaics (--nircam-match
#     --residual, written to nircam_residual_background_match.json), and the
#     image table is never read for them.  The two solves differ by a few
#     tenths of a MJy/sr on many tiles.  From the 2026-10-23 solves, 68 tiles
#     per filter, taking each tile's residual offset minus its image offset
#     and removing the median of that difference:
#
#         filter   rms     max              tiles, |difference| over 0.2
#         F480M    0.250   +0.555 (o071)    34 of 68
#         F212N    0.209   +0.494 (o067)    23 of 68
#
#     Subtracting the image offsets leaves 4% (F480M) and 14% (F212N) of the
#     residual offsets' variance, so the image solve accounts for most of
#     the pedestal spread, and the table above is the per-tile remainder.
#     14 tiles have |difference| over 0.2 MJy/sr in both filters, 13 of them
#     with the same sign.  An earlier check compared only the o105 F480M
#     pairs with its four neighbours and found them within 0.16 MJy/sr; in
#     the survey-wide solve o105 F480M differs by +0.205, near the middle of
#     the 68.
#
#     Cause, measured 2026-10-23.  Every image3 mosaic's HDRTAB records
#     per-exposure SkyMatch levels (BKGMETH='match', one BKGLEVEL per
#     exposure), and those levels were subtracted from the image mosaics.
#     The crf frames feeding the residual chain carry no such subtraction,
#     so each tile's median of data_i2d (the chain's mosaic of those frames)
#     minus image equals the mean of its HDRTAB levels (Pearson 1.000).  That
#     per-exposure sky term explains about 48% (F480M) and 38% (F212N) of
#     the per-pair residual-minus-image difference.  Most of the rest tracks
#     tile-to-tile differences in the subtracted model level within
#     overlaps, shared between the filters (r 0.80; cause untested).
#
#     The per-tile remainder is the reason the layer has its own solve: its
#     offsets describe the pixels it renders, and its table is solved over
#     the fields the residual layers are built from.  The two tables are
#     never substituted for each other.
#   * The cuts are vminmax's fixed ones (RESIDUAL_STRETCH_OVERRIDES).
#     The image bgmatch cuts are percentiles of the images, and the residual
#     table carries none, so this layer and residual vminmax differ only by
#     the offsets and can be toggled against each other to see them.
#
# vminmax and log stay uncorrected.  The AVM-HiPS layers are last-line QA, and
# a seam in them is a finding about the reduction, so the correction lives in
# this separately named flavour only.
RESIDUAL_STRETCHES = ("vminmax", "log", "bgmatch")

# Residual flavours whose entry differs from the image flavour of the same
# name.  Built from vminmax's entry rather than restating its numbers, so the
# two residual layers keep the same cuts if vminmax's ever change.
RESIDUAL_STRETCH_OVERRIDES = {
    "bgmatch": dict(STRETCHES["vminmax"], match="nircam_residual"),
}


def check_residual_stretch(stretch, residual):
    if residual and stretch not in RESIDUAL_STRETCHES:
        raise ValueError(f"no residual flavour for stretch {stretch!r}; "
                         f"residual stretches are {RESIDUAL_STRETCHES}")


def coadd_name_for(stretch=None, residual=False, satmask=False):
    """jwst_gc_treasury_hips / jwst_gc_treasury_vminmax_hips /
    jwst_gc_treasury_residual_vminmax_hips /
    jwst_gc_treasury_residual_satmask_vminmax_hips.

    The suffix goes before _hips so the names sort and read like the MIRI pair
    (jwst_gc_treasury_miri_bgmatch_hips), rather than trailing after it.
    """
    base = COADD_NAME.replace(
        "_hips", f"{residual_suffix(residual, satmask)}_hips")
    if stretch is None or stretch == DEFAULT_STRETCH:
        return base
    return base.replace("_hips", f"_{stretch}_hips")


def stretch_suffix(stretch):
    """The default flavour keeps the historical un-suffixed name.

    Renaming it would orphan every published layer and every per-observation
    HiPS already on disk, and silently break png_for/needs_build and the coadd
    glob, which matches ..._RGB_480-mean-212_hips exactly.
    """
    return "" if stretch == DEFAULT_STRETCH else f"_{stretch}"


def png_for(obs, stretch=DEFAULT_STRETCH, residual=False, satmask=False):
    return (f"{OUTDIR}/GCTreasury_{obs}_RGB_480-mean-212"
            f"{residual_suffix(residual, satmask)}{stretch_suffix(stretch)}.png")


def hips_for(obs, stretch=DEFAULT_STRETCH, residual=False, satmask=False):
    return png_for(obs, stretch, residual, satmask).replace(".png", "_hips")


def miri_suffix(bgmatch, residual=False):
    return residual_suffix(residual) + ("_bgmatch" if bgmatch else "")


def miri_png_for(obs, bgmatch=False, residual=False):
    return (f"{OUTDIR}/GCTreasury_{obs}_MIRI_F770W"
            f"{miri_suffix(bgmatch, residual)}.png")


def miri_hips_for(obs, bgmatch=False, residual=False):
    return (f"{OUTDIR}/GCTreasury_{obs}_MIRI_F770W"
            f"{miri_suffix(bgmatch, residual)}_hips")


# The monochrome star-subtracted layers use the RGB residual layer's fixed
# cuts, so a given MJy/sr is the same grey in every tile and matches the
# brightness the colour layer gives it.
MONO_STRETCH = PRIMARY_STRETCH


def mono_png_for(obs, filt):
    return f"{OUTDIR}/GCTreasury_{obs}_{filt.upper()}_residual.png"


def mono_hips_for(obs, filt):
    return mono_png_for(obs, filt).replace(".png", "_hips")


def mono_coadd_name_for(filt):
    """jwst_gc_treasury_f212n_residual_hips, and likewise for F480M."""
    return f"jwst_gc_treasury_{filt.lower()}_residual_hips"


def layer_tail(miri=False, bgmatch=False, stretch=DEFAULT_STRETCH,
               residual=False, mono=None, satmask=False):
    """The name ending shared by every per-observation layer of one coadd.

    cmd_coadd globs GCTreasury_*<tail> and strips the tail to get the key it
    checks against the active inventory -- a layer the glob picks up by mistake
    reads as superseded and is RETIRED, so no two flavours may share a tail or
    have one tail end another.

    `mono` names a MONO_FILTERS band and overrides every other argument.
    `satmask` is the NIRCam residual RGB's masked flavour only.
    """
    if satmask and (miri or mono):
        raise ValueError("satmask layers exist for the NIRCam residual RGB only")
    if mono:
        return f"_{mono.upper()}_residual_hips"
    if miri:
        return f"_MIRI_F770W{miri_suffix(bgmatch, residual)}_hips"
    return (f"_RGB_480-mean-212{residual_suffix(residual, satmask)}"
            f"{stretch_suffix(stretch)}_hips")


def miri_coadd_name_for(bgmatch=False, residual=False):
    if residual:
        return MIRI_RESIDUAL_COADD_NAME
    return MIRI_BGMATCH_COADD_NAME if bgmatch else MIRI_COADD_NAME


# Block-averaging factor for background matching.  MEASURE AT 1.
#
# Binning looks like it should be free: a pairwise median over shared sky is a
# large-scale quantity, and binning by 8 cuts the reprojected area by 64, in a
# solve that takes over two hours unbinned (image match 2 h 22 min, job
# 47187150; residual match 2 h 19 min, job 47211795; 68 tiles per filter on 4
# CPUs / 32 GB, 2026-10-23).  It is not free.  Measured against values the
# unbinned path had already produced:
#
#     pair          unbinned     bin=8      error
#     o098-o105       0.1317   -0.6077    -0.7394
#     o098-o107       1.2270    0.5990    -0.6280
#     o102-o109       0.0447   -0.5624    -0.6071
#
# A roughly constant -0.6, which is the same size as the offsets being solved
# for, so it would have corrupted every tile's correction while reading as a
# clean speedup.  Strict NaN propagation (np.mean rather than np.nanmean, so a
# partly-blank block goes blank instead of averaging its valid half) did not
# help, which rules out the footprint-edge explanation.  Running the same
# harness at factor 1 reproduced the unbinned values to -0.0000, so this is a
# property of binning and not of the comparison.
#
# The mechanism is unconfirmed.  The plausible one is that binning collapses
# the noise the full-resolution difference is dominated by, leaving asymmetric
# real structure that sigma clipping then trims off-centre -- but that is a
# hypothesis, and the number above is the measurement.  Do not re-enable this
# without re-running that comparison.
BG_MATCH_BIN = 1

MIRI_MATCH_JSON = f"{OUTDIR}/miri_background_match.json"
NIRCAM_MATCH_JSON = f"{OUTDIR}/nircam_background_match.json"
# Offsets solved on the star-subtracted mosaics, for the residual bgmatch
# flavour only (see RESIDUAL_STRETCHES).
NIRCAM_RESIDUAL_MATCH_JSON = f"{OUTDIR}/nircam_residual_background_match.json"


def nircam_match_json(table="nircam"):
    """The file a NIRCam match table lives in, by its STRETCHES "match" name.

    Every reader goes through this, and there is no fallback between the two:
    a residual tile is never rendered or judged with the image offsets, nor an
    image tile with the residual ones, whichever file happens to exist.

    Resolved at call time rather than held in a module-level dict, so the two
    paths stay patchable.
    """
    if table == "nircam":
        return NIRCAM_MATCH_JSON
    if table == "nircam_residual":
        return NIRCAM_RESIDUAL_MATCH_JSON
    raise KeyError(f"no NIRCam match table {table!r}")


def miri_measure_pairs(paths):
    """Median (A - B) over the sky each overlapping pair shares.

    The 10678 MIRI parallel steps ~2.17' between pointings with a ~1.73' field
    radius, so consecutive tiles genuinely overlap and the offsets can be tied
    to each other rather than guessed from whole-image statistics.
    """
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.stats import sigma_clipped_stats
    from reproject import reproject_interp

    keys = sorted(paths)

    def binned(data, wcs, factor=BG_MATCH_BIN):
        """Block-average, with the WCS moved to match.

        Reversing a pixel axis is not involved here, so only the scale and the
        reference pixel change: binning by f puts the new pixel centres at
        (crpix - 0.5)/f + 0.5 and multiplies the linear transform by f.
        """
        if factor <= 1:
            return data, wcs
        from astropy.nddata import block_reduce
        ny_, nx_ = data.shape
        cy_, cx_ = (ny_ // factor) * factor, (nx_ // factor) * factor
        out = block_reduce(data[:cy_, :cx_], factor, func=np.nanmean)
        w = wcs.deepcopy()
        w.wcs.crpix = [(wcs.wcs.crpix[0] - 0.5) / factor + 0.5,
                       (wcs.wcs.crpix[1] - 0.5) / factor + 0.5]
        if w.wcs.has_cd():
            w.wcs.cd = w.wcs.cd * factor
        else:
            w.wcs.cdelt = w.wcs.cdelt * factor
        return out, w

    def load(k):
        """Read one mosaic.  Deliberately NOT cached across the whole run: at
        11440x4736 a NIRCam frame is ~433 MB as float64, so holding twenty at
        once is ~8.7 GB before any reprojection buffer -- which OOM-killed this
        function on the login node with no traceback and no output."""
        hdu = next(h for h in fits.open(paths[k])
                   if h.data is not None and h.data.ndim == 2)
        return hdu.data.astype(float), WCS(hdu.header).celestial

    wcs_, shape_, box = {}, {}, {}
    for k in keys:
        with fits.open(paths[k]) as hl:
            hdu = next(h for h in hl if h.data is not None and h.data.ndim == 2)
            wcs_[k] = WCS(hdu.header).celestial
            shape_[k] = hdu.shape                    # header only, no read
        ny_, nx_ = shape_[k]
        c = wcs_[k].pixel_to_world([0, nx_ - 1, 0, nx_ - 1],
                                   [0, 0, ny_ - 1, ny_ - 1])
        box[k] = (c.ra.deg.min(), c.ra.deg.max(),
                  c.dec.deg.min(), c.dec.deg.max())

    def may_overlap(a, b):
        """Corner bounding boxes, as a cheap veto before reprojecting.

        N pointings give N(N-1)/2 pairs -- 190 for 20 NIRCam fields, and twice
        that across two filters -- while a full-frame reproject_interp of an
        11440x4736 mosaic costs seconds.  Only neighbours actually overlap, so
        the great majority of that work produces "too little shared sky" and is
        discarded.  The box test is approximate, but it only ever VETOES; the
        real intersection count below still decides which pairs count.
        """
        ra0a, ra1a, d0a, d1a = box[a]
        ra0b, ra1b, d0b, d1b = box[b]
        pad = 0.01                                   # deg, forgiving at edges
        return not (ra1a < ra0b - pad or ra1b < ra0a - pad or
                    d1a < d0b - pad or d1b < d0a - pad)

    pairs = []
    skipped = 0
    for i, a in enumerate(keys):
        partners = [b for b in keys[i + 1:] if may_overlap(a, b)]
        skipped += len(keys[i + 1:]) - len(partners)
        if not partners:
            continue
        dataA, wcsA = binned(*load(a))               # one frame held per outer
        for b in partners:
            dataB, wcsB = binned(*load(b))
            reB, _ = reproject_interp((dataB, wcsB), wcsA,
                                      shape_out=dataA.shape)
            del dataB
            m = np.isfinite(dataA) & np.isfinite(reB)
            # same area of sky as the original 5000 full-resolution pixels
            if m.sum() < max(64, 5000 // (BG_MATCH_BIN ** 2)):
                del reB
                continue
            _, med, _ = sigma_clipped_stats((dataA - reB)[m], sigma=3.0,
                                            maxiters=5)
            del reB
            # report in full-resolution pixels so the solve's area weighting
            # keeps the meaning it had before binning
            pairs.append((a, b, float(med), int(m.sum()) * BG_MATCH_BIN ** 2))
            print(f"  {a}-{b}: {m.sum():7d} shared px, median diff "
                  f"{med:+.4f}", flush=True)
    if skipped:
        print(f"  ({skipped} pair(s) vetoed by footprint before reprojecting)",
              flush=True)
    return keys, pairs


def miri_solve_offsets(keys, pairs):
    """Least-squares additive offsets from the pairwise differences.

    One equation per overlapping pair, off_a - off_b = median(A-B), plus a
    mean-zero row so the overall level of the mosaic is not dragged up or down.
    That row is belt-and-braces: lstsq with rcond=None returns the
    minimum-norm solution, which is already mean-zero, and dropping the row
    leaves both the connected and the disconnected cases unchanged.  It stays
    because it makes the constraint visible in the system rather than implicit
    in a solver flag.

    Tiles with no overlap at all get zero, which is the answer the data
    supports -- nothing ties them to the rest.
    """
    idx = {k: i for i, k in enumerate(keys)}
    rows, rhs = [], []
    for a, b, d, n in pairs:
        r = np.zeros(len(keys))
        r[idx[a]], r[idx[b]] = 1.0, -1.0
        rows.append(r * np.sqrt(n))               # weight by shared area
        rhs.append(d * np.sqrt(n))
    rows.append(np.ones(len(keys)))               # mean-zero constraint
    rhs.append(0.0)
    off, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    return {k: float(off[i]) for k, i in idx.items()}


def cmd_miri_match():
    """Measure and store MIRI background offsets and one shared stretch.

    Two separate causes of seams get fixed here.  The tiles sit on different
    sky levels (49.4 to 81.6 MJy/sr across the first six, a 1.65x spread and
    ~4.9x the per-tile noise), and each was being stretched on its OWN
    percentiles, so identical sky rendered at different grey.  The offsets tie
    the levels together; the shared limits make one brightness mean one colour
    across the whole mosaic.
    """
    import json
    from astropy.io import fits

    import time
    paths = find_i2d(MIRI_FILTER)
    # Same settle rule the builds use.  The first run of this matcher read
    # mosaics while resample was still rewriting them and measured +64.94 for a
    # pair that is really +2.67 -- a 24x error that then propagated through the
    # least-squares solve into +-33 offsets across four tiles.  Erosion did not
    # change those numbers at all, so it was never an edge effect.
    # One stat per mosaic, so a rename landing mid-loop cannot turn a skip
    # decision into a crash (see `source_mtime`).
    mtimes = {k: source_mtime(v) for k, v in paths.items()}
    for k, t in sorted(mtimes.items()):
        if t is None:
            print(f"  skipping {k}: its mosaic vanished (being regenerated?)")
            paths.pop(k)
        elif time.time() - t < SETTLE_SECONDS:
            print(f"  skipping {k}: written in the last "
                  f"{SETTLE_SECONDS // 60} min")
            paths.pop(k)
    if len(paths) < 2:
        print("need at least two settled MIRI mosaics to match")
        return 1
    print(f"matching backgrounds across {len(paths)} MIRI mosaics")
    keys, pairs = miri_measure_pairs(paths)
    if not pairs:
        print("no overlapping pairs; nothing to tie together")
        return 1
    off = miri_solve_offsets(keys, pairs)
    print("\noffsets (subtracted from each tile):")
    for k in keys:
        print(f"  {k}: {off[k]:+.4f}")

    pooled = []
    for k in keys:
        hdu = next(h for h in fits.open(paths[k])
                   if h.data is not None and h.data.ndim == 2)
        d = hdu.data.astype(float) - off[k]
        v = d[np.isfinite(d)]
        pooled.append(v[:: max(1, v.size // 200000)])
    pooled = np.concatenate(pooled)
    lo, hi = np.percentile(pooled, [1.0, 99.5])
    print(f"\nshared stretch limits from the pooled, offset-corrected data: "
          f"{lo:.4f} .. {hi:.4f}")
    # "fields" is what the solve was RUN over, which is not the same as
    # "offsets": a field with no overlapping neighbour is considered and comes
    # back unmatched.  Recording both lets the scheduler tell "nothing new has
    # arrived" from "this field can never be matched", and so re-solve on the
    # first rather than on every tick.
    json.dump({"offsets": off, "vmin": float(lo), "vmax": float(hi),
               "fields": sorted(paths),
               "pairs": [[a, b, d, n] for a, b, d, n in pairs]},
              open(MIRI_MATCH_JSON, "w"), indent=1)
    print(f"wrote {MIRI_MATCH_JSON}")
    return 0


def load_nircam_match(table="nircam"):
    """One NIRCam match table (see nircam_match_json), or None if absent."""
    import json
    fn = nircam_match_json(table)
    if not os.path.exists(fn):
        return None
    with open(fn) as fh:
        return json.load(fh)


def missing_offsets(obs, match):
    """The FILTERS a NIRCam match table has no offset for at `obs`.

    Every filter when there is no table.  An empty list means the field is
    covered; anything else is a NOMATCH in needs_build and a refusal in
    build_obs, and --list names the filters.
    """
    if not match:
        return list(FILTERS)
    return [f for f in FILTERS
            if obs not in match["filters"].get(f, {}).get("offsets", {})]


def _nircam_match_filter(filt, paths, what=""):
    """Settle-check, measure and solve one filter's mosaics.

    The part of a NIRCam match that does not care what the mosaics are,
    shared by cmd_nircam_match (images) and cmd_nircam_residual_match
    (star-subtracted).  `what` goes into the progress line: "" for the images,
    " residual" for the residuals.

    Returns (paths, keys, pairs, offsets) over the settled mosaics, or None,
    having printed why, when there is nothing to solve: fewer than two
    settled mosaics, or no overlapping pair among them.  Both callers then
    return 1 having written nothing (_nircam_match_unsolved), which a solve
    job's log reads as "rerun later".

    A mosaic written in the last SETTLE_SECONDS or vanished is dropped from
    this filter only, so a tile settling in one filter gets an offset in the
    other alone, in either table.
    """
    import time
    paths = dict(paths)
    mtimes = {k: source_mtime(v) for k, v in paths.items()}
    for k, t in sorted(mtimes.items()):
        if t is None:
            print(f"  skipping {k} ({filt}): its mosaic vanished "
                  f"(being regenerated?)")
            paths.pop(k)
        elif time.time() - t < SETTLE_SECONDS:
            print(f"  skipping {k} ({filt}): written in the last "
                  f"{SETTLE_SECONDS // 60} min")
            paths.pop(k)
    if len(paths) < 2:
        print(f"{filt}: need at least two settled mosaics to match")
        return None
    print(f"\nmatching backgrounds across {len(paths)} {filt.upper()}{what} "
          f"mosaics", flush=True)
    keys, pairs = miri_measure_pairs(paths)
    if not pairs:
        print(f"{filt}: no overlapping pairs; nothing to tie together")
        return None
    off = miri_solve_offsets(keys, pairs)
    print(f"\n{filt.upper()} offsets (subtracted from each tile):")
    for k in keys:
        print(f"  {k}: {off[k]:+.6f}")
    return paths, keys, pairs, off


def _nircam_match_unsolved(fn, cli):
    """Say that a NIRCam match wrote nothing, and return its exit status, 1.

    The tables are written only after every filter has solved, so the one
    already on disk, if any, is left exactly as it was.  This log line is
    what marks the exit 1 as a retry; an uncaught exception also exits 1,
    with a traceback in place of this line.
    """
    print(f"nothing written; {os.path.basename(fn)} is unchanged.  This "
          f"exit 1 means rerun {cli} later, once each filter has at least two "
          f"settled mosaics that overlap", flush=True)
    return 1


def _write_nircam_match(fn, out):
    """Write a NIRCam match table whole and rename it into place.

    --list and every --auto tick read these tables through needs_build, and a
    half-written one would raise there.  A run that dies mid-write (killed,
    out of memory, disk full) leaves `fn` as it was and a stray `fn`.tmp,
    which the next run overwrites; nothing reads the .tmp name.
    """
    import json
    tmp = f"{fn}.tmp"
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, fn)
    print(f"wrote {fn}")


def cmd_nircam_match():
    """Measure NIRCam background offsets and shared stretch, per filter.

    The NIRCam layers have the same two seam causes the MIRI ones did -- tiles
    sitting on different sky levels, and each stretched on its OWN percentiles
    so equal sky renders as unequal colour -- but two differences matter.

    It is a colour image, so an offset has to be solved SEPARATELY for each
    filter.  A single offset applied to both would shift brightness without
    fixing colour, and a wrong relative offset between F480M and F212N tints a
    whole tile, which is more obvious than a brightness seam, not less.

    The pair measurement and the least-squares solve are the MIRI ones
    (miri_measure_pairs / miri_solve_offsets).  They take a dict of paths and
    know nothing about the filter, so calling them once per filter is the whole
    of the difference -- worth reusing rather than reimplementing, since the
    mean-zero constraint and the shared-area weighting are the subtle parts.

    The green channel is the pixelwise mean of the two, so its shared limits
    are the mean of theirs: a pixel sitting at both filters' vmin lands exactly
    at the green vmin.

    This is the image table only.  The residual bgmatch flavour has its own,
    solved on the residuals by cmd_nircam_residual_match.

    Exit status: 0 means NIRCAM_MATCH_JSON was written.  1 after the log line
    "nothing written; nircam_background_match.json is unchanged" means a
    filter had fewer than two settled mosaics (one written in the last
    SETTLE_SECONDS, or vanished mid-regeneration) or no overlapping pair.
    That exit is a retry: submit the SLURM solve job again once the mosaics
    have settled.  Python also exits 1 on an uncaught exception (an
    unreadable FITS file, a mosaic with no 2-D HDU, MemoryError); the log
    then ends in a traceback in place of that line, and the error needs
    reading before a resubmit.  Either way the table on disk is the old one
    or the new one, whole (_write_nircam_match).  The solve is long -- 2 h
    22 min for 68 tiles per filter on 4 CPUs / 32 GB (job 47187150,
    2026-10-23) -- so it runs as its own job and --auto never starts it.
    """
    from astropy.io import fits

    inv, _ = inventory()
    out = {"filters": {}}
    for filt in FILTERS:
        solved = _nircam_match_filter(filt, inv.get(filt, {}))
        if solved is None:
            return _nircam_match_unsolved(NIRCAM_MATCH_JSON, "--nircam-match")
        paths, keys, pairs, off = solved
        pooled = []
        for k in keys:
            with fits.open(paths[k]) as hl:
                hdu = next(h for h in hl
                           if h.data is not None and h.data.ndim == 2)
                d = hdu.data.astype(float) - off[k]
            v = d[np.isfinite(d)]
            pooled.append(v[:: max(1, v.size // 200000)].copy())
            del d, v                                 # one frame at a time
        pooled = np.concatenate(pooled)
        lo, hi = np.percentile(pooled, [1.0, 99.5])
        print(f"{filt.upper()} shared stretch: {lo:.6f} .. {hi:.6f}")
        out["filters"][filt] = {
            "offsets": off, "vmin": float(lo), "vmax": float(hi),
            "pairs": [[a, b, d, n] for a, b, d, n in pairs]}

    lo_g = np.mean([out["filters"][f]["vmin"] for f in FILTERS])
    hi_g = np.mean([out["filters"][f]["vmax"] for f in FILTERS])
    out["green"] = {"vmin": float(lo_g), "vmax": float(hi_g)}
    print(f"\ngreen (pixelwise mean) shared stretch: {lo_g:.6f} .. {hi_g:.6f}")
    _write_nircam_match(NIRCAM_MATCH_JSON, out)
    return 0


def cmd_nircam_residual_match():
    """Measure NIRCam background offsets per filter on the RESIDUAL mosaics.

    For the residual bgmatch flavour; RESIDUAL_STRETCHES says why it solves
    its own offsets rather than borrowing the image ones.  The settle rule,
    the pair measurement and the solve are cmd_nircam_match's, run over the
    final-stage residuals the residual layers are built from (inventory with
    residual=True), and the result goes to NIRCAM_RESIDUAL_MATCH_JSON, never
    to the image table.

    Two differences from the image match:

    No shared cuts.  The flavour renders with the residual vminmax cuts, so a
    pooled percentile here would be a number nothing reads, and getting it
    means reading every frame a second time.  The table holds offsets and the
    pairs they were solved from.

    A residual older than its image mosaic is left out of the solve, as the
    builds leave it out (the CHAIN verdict): it is a residual of the previous
    reduction, and tying its neighbours to it would carry that reduction's sky
    level into tiles that are current.  It comes back as NOMATCH until the
    chain rewrites it and this is run again.  The skip is per filter, as are
    the SETTLING and VANISHED skips in _nircam_match_filter that both solves
    share, so a tile can end up with an offset in one filter only; needs_build
    calls that NOMATCH too, and --list names the filter it is missing.

    Exit status as cmd_nircam_match: 0 means NIRCAM_RESIDUAL_MATCH_JSON was
    written; 1 after the "nothing written; ... is unchanged" log line is a
    retry, and 1 after a traceback is an error to read first.  Here a filter
    can also fall below two mosaics through the CHAIN skip, which a partial
    chain rerun does, so that retry waits for the chain to catch up.  2 h 19
    min for 68 tiles per filter on 4 CPUs / 32 GB (job 47211795, 2026-10-23).
    """
    inv, _ = inventory(residual=True)
    image_inv, _ = inventory()
    out = {"filters": {}}
    for filt in FILTERS:
        paths = dict(inv.get(filt, {}))
        for k in sorted(paths):
            if residual_predates_image(paths[k],
                                       image_inv.get(filt, {}).get(k)):
                print(f"  skipping {k} ({filt}): residual predates the image "
                      f"mosaic; waiting for the chain to rewrite it")
                paths.pop(k)
        solved = _nircam_match_filter(filt, paths, what=" residual")
        if solved is None:
            return _nircam_match_unsolved(NIRCAM_RESIDUAL_MATCH_JSON,
                                          "--nircam-match --residual")
        _, _, pairs, off = solved
        out["filters"][filt] = {
            "offsets": off,
            "pairs": [[a, b, d, n] for a, b, d, n in pairs]}
    _write_nircam_match(NIRCAM_RESIDUAL_MATCH_JSON, out)
    return 0


def load_miri_match():
    import json
    if not os.path.exists(MIRI_MATCH_JSON):
        return None
    with open(MIRI_MATCH_JSON) as fh:
        return json.load(fh)


def build_miri_obs(obs, bgmatch=False, hips=True, residual=False):
    """One observation's MIRI F770W mosaic -> monochrome png + HiPS.

    Grayscale rather than colour: 10678's MIRI parallel observes F770W alone, so
    there is nothing to make a colour from, and a single band rendered in three
    identical channels is the format a HiPS viewer expects.

    `residual` renders the star-subtracted mosaic (find_residual_i2d) with the
    plain flavour's per-tile stretch.
    """
    if residual and bgmatch:
        raise ValueError("no background-matched residual MIRI flavour: the "
                         "match is solved on the images")
    from astropy.io import fits
    from astropy.visualization import simple_norm
    from PIL import Image
    from reproject import reproject_interp
    import pyavm
    from jwst_rgb.save_rgb import save_rgb as _save_rgb
    from jwst_rgb.save_rgb import avm_for_saved_png
    from astropy.wcs import WCS
    Image.MAX_IMAGE_PIXELS = None

    src = (find_residual_i2d if residual else find_i2d)(MIRI_FILTER).get(obs)
    if not src:
        raise RuntimeError(f"{obs}: no {MIRI_FILTER.upper()} "
                           f"{'residual ' if residual else ''}mosaic")
    os.makedirs(OUTDIR, exist_ok=True)
    hdu = next(h for h in fits.open(src)
               if h.data is not None and h.data.ndim == 2)
    d = hdu.data.astype(float)
    ny, nx = d.shape
    print(f"{obs}: MIRI {MIRI_FILTER.upper()} grid {nx}x{ny}", flush=True)

    # Two renderings of the same data.  Without bgmatch, each tile is stretched
    # on its OWN percentiles, which is what a viewer sees today and what makes
    # the seams: equal sky brightness becomes unequal grey.  With bgmatch, the
    # tile's overlap-derived offset is removed and every tile is stretched on
    # one shared pair of cuts, so equal brightness becomes equal grey.
    if bgmatch:
        match = load_miri_match()
        if not match or obs not in match["offsets"]:
            raise RuntimeError(f"{obs}: no background match available; "
                               f"run --miri-match first")
        d = d - match["offsets"][obs]
        # this astropy's simple_norm takes vmin/vmax; min_cut/max_cut is the
        # older spelling and raises TypeError here
        g = simple_norm(d, stretch="asinh", vmin=match["vmin"],
                        vmax=match["vmax"], clip=True)(d)
        print(f"  background-matched: offset {match['offsets'][obs]:+.4f}, "
              f"shared cuts {match['vmin']:.3f}..{match['vmax']:.3f}", flush=True)
    else:
        g = simple_norm(d, stretch="asinh", min_percent=1, max_percent=99.5)(d)
    mono = np.stack([np.nan_to_num(g)] * 3, axis=2)
    png = miri_png_for(obs, bgmatch, residual)
    avm = avm_for_saved_png(WCS(hdu.header).celestial, ny, nx,
                            flip=-1, transpose=Image.ROTATE_180)
    _save_rgb(np.clip(mono, 0, 1), png, avm=avm, transpose=Image.ROTATE_180,
              alpha_only_edges=True, original_data=np.stack([d] * 3, axis=2),
              hips=False)
    print(f"  wrote {png}", flush=True)

    hips_dir = None
    if hips:
        from tqdm import tqdm
        from reproject.hips import reproject_to_hips
        from jwst_rgb.landing_page import patch_hips_dir
        hips_dir = miri_hips_for(obs, bgmatch, residual)
        if os.path.exists(hips_dir):
            shutil.rmtree(hips_dir)
        reproject_to_hips(png, coord_system_out="galactic", level=None,
                          reproject_function=reproject_interp,
                          output_directory=hips_dir, threads=16,
                          properties=properties_for(hips_dir),
                          progress_bar=tqdm)
        # the CDS landing page reproject writes leaves Aladin Lite's settings
        # control off, and the reticle toggle lives inside it
        patch_hips_dir(hips_dir)
        if not os.path.isdir(os.path.join(hips_dir, "Norder3")):
            raise RuntimeError(f"{obs}: MIRI build produced no Norder3")
        print(f"  wrote {hips_dir}", flush=True)
    return png, hips_dir


def build_mono_obs(obs, filt, hips=True):
    """One tile's star-subtracted mosaic in one NIRCam filter -> grey png + HiPS.

    The source is the final-stage residual (find_residual_i2d), on its own
    grid: no reprojection, since there is no second channel to align with.
    """
    if filt not in MONO_FILTERS:
        raise ValueError(f"no monochrome layer for {filt!r}; "
                         f"filters are {MONO_FILTERS}")
    from astropy.io import fits
    from astropy.visualization import simple_norm
    from PIL import Image
    from reproject import reproject_interp
    from jwst_rgb.save_rgb import save_rgb as _save_rgb
    from jwst_rgb.save_rgb import avm_for_saved_png
    from astropy.wcs import WCS
    Image.MAX_IMAGE_PIXELS = None

    src = find_residual_i2d(filt).get(obs)
    if not src:
        raise RuntimeError(f"{obs}: no final-stage {filt.upper()} residual "
                           f"mosaic")
    os.makedirs(OUTDIR, exist_ok=True)
    hdu = next(h for h in fits.open(src)
               if h.data is not None and h.data.ndim == 2)
    d = hdu.data.astype(float)
    ny, nx = d.shape
    kw = stretch_kwargs(MONO_STRETCH)
    print(f"{obs}: {filt.upper()} residual grid {nx}x{ny}, stretch "
          f"'{MONO_STRETCH}': {kw}", flush=True)
    g = simple_norm(d, **kw)(d)
    mono = np.stack([np.nan_to_num(g)] * 3, axis=2)
    png = mono_png_for(obs, filt)
    # Same orientation handling as build_obs: the AVM describes the PNG as
    # save_rgb writes it, after flip=-1 and ROTATE_180.
    avm = avm_for_saved_png(WCS(hdu.header).celestial, ny, nx,
                            flip=-1, transpose=Image.ROTATE_180)
    _save_rgb(np.clip(mono, 0, 1), png, avm=avm, transpose=Image.ROTATE_180,
              alpha_only_edges=True, original_data=np.stack([d] * 3, axis=2),
              hips=False)
    print(f"  wrote {png}", flush=True)

    hips_dir = None
    if hips:
        from tqdm import tqdm
        from reproject.hips import reproject_to_hips
        from jwst_rgb.landing_page import patch_hips_dir
        hips_dir = mono_hips_for(obs, filt)
        if os.path.exists(hips_dir):
            shutil.rmtree(hips_dir)
        reproject_to_hips(png, coord_system_out="galactic", level=None,
                          reproject_function=reproject_interp,
                          output_directory=hips_dir, threads=16,
                          properties=properties_for(hips_dir),
                          progress_bar=tqdm)
        patch_hips_dir(hips_dir)
        if not os.path.isdir(os.path.join(hips_dir, "Norder3")):
            raise RuntimeError(f"{obs}: {filt.upper()} build produced no "
                               f"Norder3")
        print(f"  wrote {hips_dir}", flush=True)
    return png, hips_dir


def mono_needs_build(obs, filt, src, image_src=None):
    """miri_needs_build's rules for one monochrome residual layer."""
    import time
    t_src = source_mtime(src)
    if t_src is None:
        return "VANISHED"
    if time.time() - t_src < SETTLE_SECONDS:
        return "SETTLING"
    if residual_predates_image(src, image_src):
        return "CHAIN"
    png = mono_png_for(obs, filt)
    if not os.path.exists(png):
        return f"no {filt.upper()} residual png yet"
    if not os.path.isdir(os.path.join(mono_hips_for(obs, filt), "Norder3")):
        return "png exists but its HiPS is missing or incomplete"
    if t_src > os.path.getmtime(png):
        return f"{filt.upper()} residual is newer than the png"
    return None


def miri_match_is_stale(miri):
    """Has a MIRI field arrived since the background match was last solved?

    `miri` is the current {obs: path}.  Returns the reason, or None when the
    match already covers what is on disk.

    Compares against the field set the solve was RUN over rather than the
    offsets it produced.  A field with no overlapping neighbour is covered by
    the run and absent from the offsets, so comparing offsets would re-solve
    on every tick for as long as that field exists.
    """
    if not os.path.exists(MIRI_MATCH_JSON):
        return "no background match on disk"
    match = load_miri_match()
    if not match:
        return "background match unreadable"
    covered = match.get("fields")
    if covered is None:
        # written before the field set was recorded; one refresh adds it
        return "background match predates field-set tracking"
    new = sorted(set(miri) - set(covered))
    if new:
        return f"{len(new)} field(s) not in the match: {', '.join(new)}"
    return None


def miri_needs_build(obs, src, bgmatch=False, residual=False, image_src=None):
    import time
    t_src = source_mtime(src)
    if t_src is None:
        return "VANISHED"
    if time.time() - t_src < SETTLE_SECONDS:
        return "SETTLING"
    if residual and residual_predates_image(src, image_src):
        return "CHAIN"
    if bgmatch:
        # Existence of the table is not enough: it carries offsets for the
        # fields --miri-match was last run over, and build_miri_obs raises on
        # any field missing from it.  Checking only the file meant every
        # uncovered field reported "no MIRI png yet", got built, and turned up
        # as a FAILED entry on every single tick -- noise that buries real
        # failures.  Report it as what it is.
        if not os.path.exists(MIRI_MATCH_JSON):
            return "NOMATCH"
        match = load_miri_match()
        if not match or obs not in match.get("offsets", {}):
            return "NOMATCH"
    png = miri_png_for(obs, bgmatch, residual)
    if not os.path.exists(png):
        return "no MIRI png yet"
    hips = miri_hips_for(obs, bgmatch, residual)
    if not os.path.isdir(os.path.join(hips, "Norder3")):
        return "png exists but its HiPS is missing or incomplete"
    if t_src > os.path.getmtime(png):
        return "F770W i2d is newer than the png (re-reduced?)"
    if not bgmatch:
        return None
    # A new background solution changes the offset and the shared stretch for
    # EVERY tile, not only the ones whose data moved, so the whole set has to
    # be re-rendered when the match is refreshed.  Source mtime alone cannot
    # catch this -- nor can it catch the source PATH changing, which is how the
    # daophot-model mix-up survived a rebuild.
    if os.path.exists(MIRI_MATCH_JSON) and \
            os.path.getmtime(MIRI_MATCH_JSON) > os.path.getmtime(png):
        return "background match is newer than the png"
    return None


def residual_predates_image(residual_src, image_src):
    """True when a residual mosaic is older than the image mosaic beside it.

    The cataloguing chain keeps every stage it writes, so after a re-reduction
    the previous run's final-stage residual stays on disk next to the new
    image until the chain reaches that stage again, which takes days.  A
    residual built in that window would be a residual of the old reduction
    shown beside the new image layer.  A missing path on either side is not
    this case (the VANISHED verdicts cover a mosaic going away).
    """
    if not residual_src or not image_src:
        return False
    t_res, t_img = source_mtime(residual_src), source_mtime(image_src)
    return t_res is not None and t_img is not None and t_res < t_img


def needs_build(obs, inv, stretch=DEFAULT_STRETCH, residual=False,
                image_inv=None):
    """Is this observation missing an RGB, or is its RGB older than its data?

    The mtime comparison matters more than usual here: 10678 has no astrometric
    offsets table yet, so the current mosaics sit on the raw assign_wcs frame
    and are expected to be re-reduced once the tie is measured.  When that
    happens the i2d files are rewritten and every product built from them must
    be rebuilt -- silently serving the pre-tie version is the failure mode.

    For a residual flavour, `image_inv` is the image inventory; a residual
    older than its image returns CHAIN (see residual_predates_image) and is
    left for the chain to rewrite.

    A background-matched flavour is judged against its own table only
    (stretch_match / nircam_match_json): image bgmatch against the image
    match, residual bgmatch against the residual one.  A field the table does
    not cover is NOMATCH, and a table newer than the png is a rebuild.
    """
    import time
    # A mosaic that changed in the last few minutes may still be being written;
    # building from it would produce a truncated RGB that then looks up to date.
    for f in FILTERS:
        src = inv[f].get(obs)
        if not src:
            continue
        mtime = source_mtime(src)
        if mtime is None:
            return "VANISHED"
        if time.time() - mtime < SETTLE_SECONDS:
            return "SETTLING"
    if residual and image_inv is not None and any(
            residual_predates_image(inv[f].get(obs),
                                    (image_inv.get(f) or {}).get(obs))
            for f in FILTERS):
        return "CHAIN"
    table = stretch_match(stretch, residual)
    if table:
        # Same rule as MIRI: the table existing is not enough, because
        # build_obs raises on a field the table does not cover.  Reporting it
        # as NOMATCH keeps those fields out of the FAILED list on every tick.
        # Partial coverage is NOMATCH too.  Both solves drop a SETTLING or
        # VANISHED mosaic per filter (_nircam_match_filter), and the residual
        # solve also drops a CHAIN one per filter, so either table can hold
        # a tile's offset in one filter only.  The verdict stays the bare
        # string, which callers compare; _match_status_lines says which
        # filter is missing.
        if missing_offsets(obs, load_nircam_match(table)):
            return "NOMATCH"
    # `inv` has to be the inventory of the same kind -- inventory(residual) --
    # since the source mtimes below are read from it.  A regenerated chain
    # rewrites its final-stage residual, which then rebuilds like a
    # re-reduction.
    png = png_for(obs, stretch=stretch, residual=residual)
    if not os.path.exists(png):
        return "no RGB yet"
    # The HiPS has to be checked separately.  A run killed between writing the
    # png and finishing the pyramid leaves a png NEWER than its sources, which
    # every later tick then reads as up to date -- so the observation silently
    # never reaches the coadd.  That happened to o135_nrcb.
    hips = hips_for(obs, stretch=stretch, residual=residual)
    if not os.path.isdir(os.path.join(hips, "Norder3")):
        return "RGB exists but its HiPS is missing or incomplete"
    if table and os.path.exists(nircam_match_json(table)) and \
            os.path.getmtime(nircam_match_json(table)) > os.path.getmtime(png):
        # A new solution changes the offset (and, for the image flavour, the
        # shared cuts) for every field, not only for the ones whose data
        # moved.
        return "background match is newer than the png"
    t_png = os.path.getmtime(png)
    for f in FILTERS:
        src = inv[f].get(obs)
        if not src:
            continue
        mtime = source_mtime(src)
        if mtime is None:
            return "VANISHED"
        if mtime > t_png:
            return f"{f.upper()} i2d is newer than the RGB (re-reduced?)"
    return None


def nircam_flavours():
    """(residual, stretch) for every NIRCam layer, image flavours first."""
    return ([(False, k) for k in sorted(STRETCHES)] +
            [(True, k) for k in RESIDUAL_STRETCHES])


#: (residual, bgmatch) for every MIRI layer, image flavours first.
MIRI_FLAVOURS = ((False, False), (False, True), (True, False))

# Hours of building an --auto run may START, after which it stops building and
# coadds what it has.  The cron job's wall is 8 h, and coadding only happens
# once every build is done: 43089429 (2026-09-23) built 51 layers in 8 h and
# was killed before its coadd, so none of them reached a mosaic that tick.
# The residual flavours add a build per tile per flavour on top of that, so
# the budget is what lets a backlog drain over several ticks instead of timing
# out on every one.  Two hours are left for the coadds and a one-build overrun.
DEFAULT_BUILD_BUDGET_H = 6.0


def _pending_summary():
    """What an unblocked --auto tick would build right now, as display lines.

    Read-only: used to report work stuck behind a held lock.  Returns
    (pending, waiting).  `pending` has one line per build the lock is
    holding back, and cmd_auto counts those.  `waiting` has one line per
    background-matched NIRCam flavour with NOMATCH fields, which wait on a
    --nircam-match run that no tick makes; they are listed apart so they
    stay visible without being counted as builds.
    """
    out = []
    nomatch = {}
    image_inv = None
    for residual in (False, True):
        inv, obs_all = inventory(residual=residual)
        if not residual:
            image_inv = inv
        ready = [o for o in obs_all if all(o in inv[f] for f in FILTERS)]
        for r, stretch in nircam_flavours():
            if r != residual:
                continue
            tag = f"residual/{stretch}" if residual else stretch
            for o in ready:
                why = needs_build(o, inv, stretch=stretch, residual=residual,
                                  image_inv=image_inv if residual else None)
                if why == "NOMATCH":
                    nomatch.setdefault((residual, tag), []).append(o)
                    continue
                # VANISHED joins SETTLING as a not-buildable-right-now verdict
                # rather than pending work: nothing is waiting on it, the tile
                # is mid-regeneration and comes back on a later tick.  CHAIN
                # waits on the cataloguing chain to rewrite the residual.
                if why and why not in ("SETTLING", "VANISHED", "CHAIN"):
                    out.append(f"{o} NIRCam/{tag} -- {why}")
    waiting = [f"{len(obs)} field(s) waiting on --nircam-match"
               f"{' --residual' if residual else ''} (NIRCam/{tag})"
               for (residual, tag), obs in nomatch.items()]
    miri_images = find_i2d(MIRI_FILTER)
    for residual, bgmatch in MIRI_FLAVOURS:
        miri = find_residual_i2d(MIRI_FILTER) if residual else miri_images
        tag = "MIRI+res" if residual else "MIRI+bg" if bgmatch else "MIRI"
        for o, src in sorted(miri.items()):
            why = miri_needs_build(o, src, bgmatch, residual,
                                   image_src=miri_images.get(o))
            # The same exclusions as the NIRCam loop above, and NOMATCH goes
            # in neither list: a field the MIRI table does not cover fails
            # if built (jwst_scripts#13), and an unblocked tick refreshes
            # that table itself (miri_match_is_stale), so there is no
            # hand-run solve to report.
            if why and why not in ("SETTLING", "NOMATCH", "VANISHED", "CHAIN"):
                out.append(f"{o} {tag} -- {why}")
    for filt in MONO_FILTERS:
        for o, src in sorted(find_residual_i2d(filt).items()):
            why = mono_needs_build(o, filt, src,
                                   image_src=image_inv.get(filt, {}).get(o))
            if why and why not in ("SETTLING", "VANISHED", "CHAIN"):
                out.append(f"{o} {filt.upper()}+res -- {why}")
    return out, waiting


def _coadd_repair(out, **flavour):
    """Why this flavour's coadd needs rebuilding with no new layer, or None.

    `flavour` is the keyword set coadd_layer_glob takes.  Needs per-observation
    layers on disk: a flavour with none would make cmd_coadd return 1 every
    tick.  Also names a layer newer than the manifest.  Reads a few files; never fingerprints tiles (plan_coadd does that).
    """
    from jwst_rgb.incremental_coadd import (
        coadd_repair_reason, newer_layer_reason)
    layers = coadd_layer_glob(**flavour)
    return (coadd_repair_reason(out, layers)
            or newer_layer_reason(out, layers))


def cmd_auto(publish=False, budget_hours=DEFAULT_BUILD_BUDGET_H):
    """Build whatever is buildable and not yet built, then recoadd if anything
    changed.  Safe to run on a schedule: a lock file keeps a slow build from
    overlapping the next tick, and nothing is rebuilt unless its source moved.

    Builds stop being started once `budget_hours` have passed; whatever is
    left waits for the next tick, and what was built is coadded now.  Every
    image flavour is tried before any residual one, so the residual layers
    wait behind an image backlog: a survey-wide re-reduction (~57 tiles x 4
    image flavours) holds them back for several ticks.
    """
    import time
    lock = f"{OUTDIR}/.auto.lock"
    os.makedirs(OUTDIR, exist_ok=True)
    if os.path.exists(lock):
        age = time.time() - os.path.getmtime(lock)
        holder = _read_lock(lock)
        stale, why = lock_staleness(holder, age)
        if not stale:
            # Say what is WAITING, not just that we are blocked.  A long
            # rebuild holding this lock starves the cron silently: every tick
            # printed one line and exited, so three observations whose L3
            # landed mid-rebuild sat unbuilt for hours and the only trace was
            # needs_build reporting "no RGB yet" to nobody.  A held lock with
            # nothing pending is routine; a held lock with work queued behind
            # it is worth seeing in the log.
            print(f"another run holds the lock ({age / 60:.0f} min old; "
                  f"{why}); exiting")
            # Two independent things can fail here, so they get separate
            # handlers: an unreadable lock file must not also cost us the
            # pending list, which is the half that actually says what is stuck.
            try:
                print(f"  {lock} says: {open(lock).read().strip()}")
            except OSError as exc:
                print(f"  (could not read the lock file: "
                      f"{type(exc).__name__}: {exc})")
            try:
                pending, waiting = _pending_summary()
            except (OSError, KeyError, ValueError, TypeError) as exc:
                print(f"  (could not summarise pending work: "
                      f"{type(exc).__name__}: {exc})")
            else:
                if pending:
                    print(f"  WAITING ON THE LOCK: {len(pending)} item(s)")
                    for line in pending:
                        print(f"    {line}")
                else:
                    print("  nothing pending behind it")
                # After the count and outside it: these wait on a hand-run
                # --nircam-match, and releasing the lock builds none of them.
                for line in waiting:
                    print(f"  {line}")
            return 0
        print(f"stale lock ({why}); taking it")
        # Only the lock that was judged stale: if it was released and
        # re-claimed since we read it, leave the new holder's file alone and
        # let the O_EXCL claim below fail.
        _remove_lock_if_unchanged(lock, holder)
    try:
        claim = _claim_lock(lock, "--auto")
    except FileExistsError:
        print("another run took the lock as this one started; exiting")
        return 0
    try:
        deadline = time.time() + budget_hours * 3600
        deferred = []
        # Residual builds held by a CHAIN verdict.  Counted in the tick log
        # because nothing else reports them: they are not pending on the lock,
        # and a chain that never reruns would leave them waiting silently.
        chained = []

        def out_of_time(what):
            # Checked before each build, never inside one: a build is ~9 min,
            # so the overrun past the budget is one build at most.
            if time.time() < deadline:
                return False
            deferred.append(what)
            return True

        built = {fl: [] for fl in nircam_flavours()}
        miri_built = {fl: [] for fl in MIRI_FLAVOURS}
        mono_built = {f: [] for f in MONO_FILTERS}
        failed = []
        # Taken by the image passes and read by the residual ones, which run
        # after them, for the residual-older-than-image check.
        image_inv, miri_images = {}, {}

        def nircam_pass(residual):
            inv, obs_all = inventory(residual=residual)
            if not residual:
                image_inv.update(inv)
            ready = [o for o in obs_all if all(o in inv[f] for f in FILTERS)]
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
                  f"{len(ready)} observation(s) complete in all filters"
                  f"{' (residual)' if residual else ''}")
            stretches = RESIDUAL_STRETCHES if residual else sorted(STRETCHES)
            for stretch in stretches:
                tag = f"residual/{stretch}" if residual else stretch
                for o in ready:
                    why = needs_build(o, inv, stretch=stretch,
                                      residual=residual,
                                      image_inv=image_inv if residual else None)
                    if why == "VANISHED":
                        print(f"  {o} {tag}: a source mosaic went away while "
                              f"this tick was running (stale-tagged for "
                              f"regeneration?); skipping it this time")
                        continue
                    if why == "CHAIN":
                        print(f"  {o} {tag}: residual predates the image "
                              f"mosaic; waiting for the chain to rewrite it")
                        chained.append(f"{o} {tag}")
                        continue
                    if why == "SETTLING":
                        print(f"  {o} {tag}: source written in the last "
                              f"{SETTLE_SECONDS // 60} min; leaving it to settle")
                        continue
                    if why == "NOMATCH":
                        # Not solved here.  A NIRCam match reprojects every
                        # overlapping pair at full resolution: on 2026-10-23,
                        # with 68 tiles per filter on 4 CPUs / 32 GB, the
                        # image solve took 2 h 22 min (job 47187150) and the
                        # residual solve 2 h 19 min (47211795).  At that pace
                        # the two solves would take most of a tick's 6 h build
                        # budget, so each runs as its own SLURM job, and one
                        # that exits 1 after logging "nothing written" is
                        # rerun later (cmd_nircam_match).
                        print(f"  {o} {tag}: no background match for this "
                              f"field; run --nircam-match"
                              f"{' --residual' if residual else ''}")
                        continue
                    if not why:
                        print(f"  {o} {tag}: up to date")
                        continue
                    if out_of_time(f"{o} {tag}"):
                        continue
                    print(f"  {o} {tag}: building -- {why}", flush=True)
                    try:
                        _, hd = build_obs(o, stretch=stretch, residual=residual)
                    except Exception as exc:               # keep going on the rest
                        print(f"  {o} {tag}: FAILED {type(exc).__name__}: {exc}",
                              flush=True)
                        failed.append(f"{o}:{tag}")
                        continue
                    if hd:
                        try:
                            check_orientation(hd, inv[TARGET_FILTER][o])
                        except (RuntimeError, OSError, ValueError, TypeError,
                                KeyError) as exc:
                            print(f"  {o} {tag}: orientation check unavailable "
                                  f"({type(exc).__name__}: {exc})", flush=True)
                    built[(residual, stretch)].append(o)

        def miri_pass(residual):
            # MIRI parallel: its own field, its own monochrome layers, its own
            # coadds.  Two image flavours of every tile -- plain and
            # background-matched -- so the two mosaics can be compared directly
            # on the same sky, and one residual flavour.
            miri = (find_residual_i2d if residual else find_i2d)(MIRI_FILTER)
            print(f"  {len(miri)} MIRI {MIRI_FILTER.upper()} "
                  f"{'residual ' if residual else ''}mosaic(s)")
            if not residual:
                miri_images.update(miri)
                # Without this the background-matched flavour silently stops
                # tracking the survey: fields that land after the last hand-run
                # solve report NOMATCH for ever.  Re-rendering follows on its
                # own, since miri_needs_build treats a match newer than a png
                # as stale.
                why = miri_match_is_stale(miri)
                if why:
                    print(f"  refreshing the MIRI background match -- {why}",
                          flush=True)
                    try:
                        cmd_miri_match()
                    except (OSError, ValueError, TypeError, KeyError,
                            RuntimeError) as exc:
                        print(f"  MIRI match FAILED {type(exc).__name__}: "
                              f"{exc}; the bgmatch flavour will be left as it "
                              f"is", flush=True)
            for fl in [f for f in MIRI_FLAVOURS if f[0] == residual]:
                bgmatch = fl[1]
                tag = ("MIRI+res" if residual else
                       "MIRI+bg" if bgmatch else "MIRI")
                for o, src in sorted(miri.items()):
                    why = miri_needs_build(o, src, bgmatch, residual,
                                           image_src=miri_images.get(o))
                    if why == "VANISHED":
                        print(f"  {o} {tag}: its mosaic went away while this "
                              f"tick was running (stale-tagged for "
                              f"regeneration?); skipping it this time")
                        continue
                    if why == "CHAIN":
                        print(f"  {o} {tag}: residual predates the image "
                              f"mosaic; waiting for the chain to rewrite it")
                        chained.append(f"{o} {tag}")
                        continue
                    if why == "SETTLING":
                        print(f"  {o} {tag}: source written in the last "
                              f"{SETTLE_SECONDS // 60} min; leaving it to settle")
                        continue
                    if why == "NOMATCH":
                        print(f"  {o} {tag}: no background match on disk; "
                              f"run --miri-match")
                        continue
                    if not why:
                        print(f"  {o} {tag}: up to date")
                        continue
                    if out_of_time(f"{o} {tag}"):
                        continue
                    print(f"  {o} {tag}: building -- {why}", flush=True)
                    try:
                        _, hd = build_miri_obs(o, bgmatch=bgmatch,
                                               residual=residual)
                    except (RuntimeError, OSError, ValueError,
                            TypeError, KeyError) as exc:
                        print(f"  {o} {tag}: FAILED {type(exc).__name__}: {exc}",
                              flush=True)
                        failed.append(f"{o}:{tag}")
                        continue
                    if hd:
                        try:
                            check_orientation(hd, src)
                        except (RuntimeError, OSError, ValueError, TypeError,
                                KeyError) as exc:
                            print(f"  {o} {tag}: orientation check unavailable "
                                  f"({type(exc).__name__}: {exc})", flush=True)
                    miri_built[fl].append(o)

        def mono_pass():
            # One grey layer per NIRCam filter from the same residuals the
            # colour residual layers use.  Last, since it is the newest view.
            for filt in MONO_FILTERS:
                tag = f"{filt.upper()}+res"
                for o, src in sorted(find_residual_i2d(filt).items()):
                    why = mono_needs_build(o, filt, src,
                                           image_src=image_inv.get(filt, {}).get(o))
                    if why == "VANISHED":
                        print(f"  {o} {tag}: its mosaic went away while this "
                              f"tick was running; skipping it this time")
                        continue
                    if why == "CHAIN":
                        print(f"  {o} {tag}: residual predates the image "
                              f"mosaic; waiting for the chain to rewrite it")
                        chained.append(f"{o} {tag}")
                        continue
                    if why == "SETTLING":
                        print(f"  {o} {tag}: source written in the last "
                              f"{SETTLE_SECONDS // 60} min; leaving it to settle")
                        continue
                    if not why:
                        print(f"  {o} {tag}: up to date")
                        continue
                    if out_of_time(f"{o} {tag}"):
                        continue
                    print(f"  {o} {tag}: building -- {why}", flush=True)
                    try:
                        _, hd = build_mono_obs(o, filt)
                    except (RuntimeError, OSError, ValueError,
                            TypeError, KeyError) as exc:
                        print(f"  {o} {tag}: FAILED {type(exc).__name__}: {exc}",
                              flush=True)
                        failed.append(f"{o}:{tag}")
                        continue
                    if hd:
                        try:
                            check_orientation(hd, src)
                        except (RuntimeError, OSError, ValueError, TypeError,
                                KeyError) as exc:
                            print(f"  {o} {tag}: orientation check unavailable "
                                  f"({type(exc).__name__}: {exc})", flush=True)
                    mono_built[filt].append(o)

        # Every image flavour before any residual one, so a tick that runs out
        # of budget spends it on the layers the viewers show by default.
        for residual in (False, True):
            nircam_pass(residual)
            miri_pass(residual)
        mono_pass()
        if deferred:
            print(f"build budget of {budget_hours:g} h used up; "
                  f"{len(deferred)} build(s) left for the next tick: "
                  f"{', '.join(deferred)}")
        if chained:
            print(f"{len(chained)} residual build(s) waiting for their chain "
                  f"to rewrite a residual older than its image: "
                  f"{', '.join(chained)}")

        for fl in nircam_flavours():
            residual, stretch = fl
            name = coadd_name_for(stretch, residual=residual)
            repair = _coadd_repair(f"{OUTDIR}/{name}", stretch=stretch,
                                   residual=residual)
            if built[fl] or repair:
                if built[fl]:
                    print(f"built {len(built[fl])} for {name}: "
                          f"{', '.join(built[fl])} -- recoadding")
                else:
                    print(f"repairing {name}: {repair}")
                if cmd_coadd(stretch=stretch, residual=residual):
                    # the input guard refuses by returning non-zero; without
                    # this the tick prints its reason and still reports success
                    failed.append(f"coadd:{name}")
            else:
                print(f"nothing new for {name}; left alone")
        if any(built.values()) and publish:
            cmd_publish()
        for fl in MIRI_FLAVOURS:
            residual, bgmatch = fl
            name = miri_coadd_name_for(bgmatch, residual)
            repair = _coadd_repair(f"{OUTDIR}/{name}", miri=True,
                                   bgmatch=bgmatch, residual=residual)
            if miri_built[fl] or repair:
                if miri_built[fl]:
                    print(f"built {len(miri_built[fl])} for {name}: "
                          f"{', '.join(miri_built[fl])} -- recoadding")
                else:
                    print(f"repairing {name}: {repair}")
                if cmd_coadd(miri=True, bgmatch=bgmatch, residual=residual):
                    failed.append(f"coadd:{name}")
            else:
                print(f"nothing new for {name}; left alone")
        if any(miri_built.values()) and publish:
            cmd_publish()
        for filt in MONO_FILTERS:
            name = mono_coadd_name_for(filt)
            repair = _coadd_repair(f"{OUTDIR}/{name}", mono=filt)
            if mono_built[filt] or repair:
                if mono_built[filt]:
                    print(f"built {len(mono_built[filt])} for {name}: "
                          f"{', '.join(mono_built[filt])} -- recoadding")
                else:
                    print(f"repairing {name}: {repair}")
                if cmd_coadd(mono=filt):
                    failed.append(f"coadd:{name}")
            else:
                print(f"nothing new for {name}; left alone")
        if any(mono_built.values()) and publish:
            cmd_publish()
        if failed:
            print(f"FAILED: {', '.join(failed)}")
            return 1
        return 0
    finally:
        _release_lock(lock, claim)


def cmd_publish():
    """Copy the coadd and every per-observation HiPS into the web tree.

    Staged: build into <name>.new, move the old aside, move the new in.  The
    destination is a live web root, so a direct copy would serve a partial
    pyramid for the duration.
    """
    import time
    # Seconds, not just the date: with a date-only stamp a second run on the
    # same day finds {n}_stale_{stamp} already there and shutil.move puts the
    # live tree INSIDE it rather than beside it.
    stamp = time.strftime("%Y%m%dT%H%M%S")
    src = []
    for stretch in sorted(STRETCHES):
        sfx = stretch_suffix(stretch)
        src.append(f"{OUTDIR}/{coadd_name_for(stretch)}")
        src += sorted(glob.glob(
            f"{OUTDIR}/GCTreasury_*_RGB_480-mean-212{sfx}_hips"))
    if DEFAULT_STRETCH in STRETCHES:
        # the un-suffixed glob also matches every suffixed flavour
        others = [f"_{k}_hips" for k in STRETCHES if k != DEFAULT_STRETCH]
        keep, seen = [], set()
        for d in src:
            b = os.path.basename(d)
            if b.endswith("_RGB_480-mean-212_hips") and any(o in b for o in others):
                continue
            if d not in seen:
                seen.add(d)
                keep.append(d)
        src = keep
    # The MIRI coadds were never in this list, so a rebuilt one stayed in the
    # build tree.  The per-field MIRI layers stay out deliberately: the mosaic
    # is the product, and 34 more trees is a lot of rsync for nothing.
    src += [f"{OUTDIR}/{MIRI_COADD_NAME}",
            f"{OUTDIR}/{MIRI_BGMATCH_COADD_NAME}"]
    # Residual flavours: the coadds only, like MIRI.  Per-field residual
    # layers would double the per-field NIRCam trees for a view no page links.
    src += [f"{OUTDIR}/{coadd_name_for(k, residual=True)}"
            for k in RESIDUAL_STRETCHES]
    src += [f"{OUTDIR}/{MIRI_RESIDUAL_COADD_NAME}"]
    src += [f"{OUTDIR}/{mono_coadd_name_for(f)}" for f in MONO_FILTERS]
    for s in src:
        if not os.path.isdir(os.path.join(s, "Norder3")):
            print(f"  skipping {os.path.basename(s)}: no Norder3")
            continue
        n = os.path.basename(s)
        dest, stage = f"{WEB}/{n}", f"{WEB}/{n}.new"
        shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(s, stage)
        if os.path.isdir(dest):
            aside = f"{WEB}/{n}_stale_{stamp}"
            if os.path.exists(aside):                  # same-second re-run
                shutil.rmtree(aside, ignore_errors=True)
            shutil.move(dest, aside)
        shutil.move(stage, dest)
        _prune_stale(n)
        print(f"  published {n}")
    return 0


# How many superseded copies of a layer to keep in the web root.  These are
# full tile pyramids and there are 50+ layers, so without a cap every publish
# leaves another complete copy behind in a live web root.
KEEP_STALE = 1


def _prune_stale(name):
    """Drop all but the newest KEEP_STALE `<name>_stale_*` trees."""
    old = sorted(glob.glob(f"{WEB}/{name}_stale_*"))
    for d in old[:-KEEP_STALE] if KEEP_STALE else old:
        if os.path.isdir(d):
            shutil.rmtree(d, ignore_errors=True)
            print(f"    pruned {os.path.basename(d)}")


def _read_props(d):
    out = {}
    fn = os.path.join(d, "properties")
    if not os.path.exists(fn):
        return out
    for ln in open(fn):
        if "=" in ln and not ln.startswith("#"):
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def set_union_view(coadd_dir, layers):
    """Point the coadd's default view at ALL of its layers, not one of them.

    coadd_hips copies hips_initial_ra/dec/fov straight from a single input, so
    loading the mosaic drops the viewer onto whichever tile that happened to be
    -- with 139 pointings eventually, that means opening the survey zoomed into
    one field and seeing nothing else.  Replace it with the bounding circle of
    every layer: mean direction of the centres, radius large enough to contain
    each layer's own field of view.
    """
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    cen, fovs = [], []
    for L in layers:
        pr = _read_props(L)
        try:
            cen.append(SkyCoord(float(pr["hips_initial_ra"]),
                                float(pr["hips_initial_dec"]), unit="deg"))
            fovs.append(float(pr["hips_initial_fov"]))
        except (KeyError, ValueError):
            continue
    if not cen:
        print("  no layer view metadata; leaving the default view alone")
        return
    sc = SkyCoord(cen)
    v = np.stack([sc.cartesian.x.value, sc.cartesian.y.value,
                  sc.cartesian.z.value]).mean(axis=1)
    n = np.linalg.norm(v)
    if n == 0:
        print("  layers are antipodal; leaving the default view alone")
        return
    ctr = SkyCoord(*(v / n), representation_type="cartesian").spherical
    ctr = SkyCoord(ctr.lon, ctr.lat)
    radius = max(float(ctr.separation(c).deg) + f / 2.0
                 for c, f in zip(cen, fovs))
    fov = 2.0 * radius
    fn = os.path.join(coadd_dir, "properties")
    if not os.path.exists(fn):
        # the live NIRCam coadd directory has Norder* and no properties, so
        # this is reachable rather than theoretical
        print(f"  no properties in {os.path.basename(coadd_dir)}; "
              f"cannot set the default view")
        return
    lines, seen = [], set()
    repl = {"hips_initial_ra": f"{ctr.ra.deg:.10f}",
            "hips_initial_dec": f"{ctr.dec.deg:.10f}",
            "hips_initial_fov": f"{fov:.10f}"}
    for ln in open(fn).read().rstrip("\n").split("\n"):
        k = ln.split("=", 1)[0].strip() if "=" in ln else None
        if k in repl:
            lines.append(f"{k:20s} = {repl[k]}")
            seen.add(k)
        else:
            lines.append(ln)
    for k, v_ in repl.items():
        if k not in seen:
            lines.append(f"{k:20s} = {v_}")
    open(fn, "w").write("\n".join(lines) + "\n")
    print(f"  default view set to cover {len(cen)} layer(s): "
          f"{ctr.ra.deg:.5f} {ctr.dec.deg:+.5f} fov={fov:.5f} deg")


# --- the build lock -----------------------------------------------------------
# `.auto.lock` is shared with the HiPS publisher (`publish_hips_layers.py` in
# keflavich/jwst-gc-pipeline), which judges it by the same rule: a holder whose
# SLURM job is still listed keeps its lock, a holder whose job has left the
# queue loses it, and a lock with no usable job id is judged by its age.  The
# constants and `job_liveness` below are copied from there (PR #1288) so that
# both sides agree on which lock is stale; change them together.
#
# Why the age alone is not enough (keflavich/jwst-gc-pipeline#953, 2026-12-31):
# the gctreasury_auto job has an 8 h wall, and a 6 h age limit lets a second
# run take the lock from a LIVE builder in hours 6-8.  And why an unowned
# release is not enough: a crashed run's `finally` deleted the lock a later run
# had taken from it, so a third run found no lock and claimed one while the
# second was still building.
#
#: A lock with no usable liveness information (no job id, or `squeue` cannot
#: answer) is taken over after this long.  Longer than the 8 h job wall.
LOCK_STALE_S = 10 * 3600
#: A holder whose job is still listed keeps its lock up to this age.  It bounds
#: a hung node, whose job `squeue` keeps listing.
LOCK_JOB_ALIVE_MAX_S = 10 * 3600
#: A lock whose job has left the queue is released once it is this old.  The
#: grace covers the gap between the job id being written and `squeue` listing
#: it, and a job that is requeued.
LOCK_JOB_GONE_GRACE_S = 600
#: Time limit for one `squeue` call.
SQUEUE_TIMEOUT_S = 30
#: States in which a job can be the holder of the lock: a process that wrote
#: the lock is executing, so the job that runs it is executing too.
_JOB_ALIVE = frozenset({"RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED",
                        "RESIZING", "SIGNALING", "STAGE_OUT"})
#: States in which a listed job is certainly NOT running the process that
#: wrote the lock.  scrontab reuses one job id for every run of an entry, and
#: between runs that id is listed `PENDING` (BeginTime), or `REQUEUED` in
#: sacct.  Counting those as alive kept the lock of a run killed at its wall
#: for the whole `LOCK_JOB_ALIVE_MAX_S`, and the next run, carrying the SAME
#: id, waited on a lock no live process held
#: (keflavich/jwst-gc-pipeline#1534, 2027-01-01).
_JOB_NOT_HOLDER = frozenset({"PENDING", "REQUEUED", "REQUEUE_HOLD",
                             "REQUEUE_FED"})
_JOB_ENDED = frozenset({"COMPLETED", "CANCELLED", "FAILED", "TIMEOUT",
                        "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED",
                        "BOOT_FAIL", "DEADLINE"})


def lock_job_id(text):
    """The SLURM job id in a lock line (`pid iso what job=<id>`), or None.

    `job=none` (a run outside SLURM), a line with no `job=` (the format before
    this field existed) and `None` (an unreadable lock) all give None.
    """
    m = re.search(r"\bjob=(\d+)\b", text or "")
    return m.group(1) if m else None


def job_liveness(job_id):
    """``'alive'``, ``'gone'`` or ``'unknown'`` for a SLURM job id.

    ``'gone'`` needs positive evidence: an empty listing, a terminal state, or
    the "Invalid job id" error `squeue` gives for an id it has forgotten.  A
    missing `squeue`, a timeout or any other failure is ``'unknown'`` and the
    caller falls back to the age rule.
    """
    try:
        res = subprocess.run(["squeue", "-h", "-j", str(job_id), "-o", "%T"],
                             capture_output=True, text=True,
                             timeout=SQUEUE_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"  squeue for job {job_id} failed ({exc!r}); "
              f"judging the lock by age", file=sys.stderr)
        return "unknown"
    if res.returncode != 0:
        if "invalid job id" in (res.stderr or "").lower():
            return "gone"
        print(f"  squeue for job {job_id} exited {res.returncode} "
              f"({(res.stderr or '').strip()}); judging the lock by age",
              file=sys.stderr)
        return "unknown"
    states = {ln.strip().upper() for ln in res.stdout.splitlines()
              if ln.strip()}
    if not states:
        return "gone"
    if states & _JOB_ALIVE:
        return "alive"
    if states <= _JOB_ENDED | _JOB_NOT_HOLDER:
        if states & _JOB_NOT_HOLDER:
            print(f"  squeue lists job {job_id} as "
                  f"{'/'.join(sorted(states & _JOB_NOT_HOLDER))}, which "
                  f"cannot be the holder of a lock; treating it as gone",
                  file=sys.stderr)
        return "gone"
    return "unknown"


def lock_holder_pid(text):
    """The pid in a lock line (`pid iso what job=<id>`), or None."""
    m = re.match(r"\s*(\d+)\s", text or "")
    return int(m.group(1)) if m else None


def pid_is_running(pid):
    """Whether ``pid`` is a live process on THIS host; None if it is not a pid
    that can be asked about."""
    if pid is None or pid <= 0:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True                        # it exists; it is someone else's
    except OverflowError:
        return None
    return True


def own_job_holder_state(job, text):
    """``'gone'``, ``'alive'`` or None for a lock that names OUR OWN job id.

    scrontab gives every run of an entry the same `SLURM_JOB_ID`, so a lock
    naming our own id was written either by this process or by an earlier run
    that died holding it, and `squeue` cannot tell them apart: it lists the id
    RUNNING because of us.  The holder's pid can.  A pid that is not running
    here is an earlier run's (``'gone'``); one that is running belongs to this
    same job (``'alive'``).

    None when the lock is not ours to judge this way: a different job id runs
    on some other node, where a pid here means nothing, so the pid check is
    for our own job id ALONE; or there is no pid to ask about.
    """
    own = os.environ.get("SLURM_JOB_ID")
    if not own or str(job) != own:
        return None
    running = pid_is_running(lock_holder_pid(text))
    if running is None:
        return None
    return "alive" if running else "gone"


def lock_staleness(text, age):
    """``(stale, why)`` for a lock holding ``text`` that is ``age`` seconds old.

    ``text`` is the lock file's contents, or None if it could not be read.  A
    lock naming a SLURM job is judged by that job first: a listed job keeps it
    (up to `LOCK_JOB_ALIVE_MAX_S`) however old it is, and an unlisted one
    loses it after `LOCK_JOB_GONE_GRACE_S`, which recovers a builder killed at
    its wall without waiting for the age limit.  A lock with no job id, or a
    `squeue` that cannot answer, falls back to `LOCK_STALE_S`.  A job that is
    only queued (`PENDING`, `REQUEUED`: scrontab's state between runs) is not a
    holder, and neither is our OWN job id with a holder pid that is not running
    here (`own_job_holder_state`).

    ``why`` names the job (or says there is none), for the log line.
    """
    job = lock_job_id(text)
    gone = f"job {job} has left the queue"
    state = own_job_holder_state(job, text) if job else None
    if state == "gone":
        gone = (f"job {job} is this run's own id and its holder, pid "
                f"{lock_holder_pid(text)}, is not running here; left over "
                f"from an earlier run")
    elif state is None:
        state = job_liveness(job) if job else "unknown"
    h = age / 3600
    if state == "alive":
        if age > LOCK_JOB_ALIVE_MAX_S:
            return True, (f"{h:.1f} h old; job {job} is still listed, past "
                          f"the {LOCK_JOB_ALIVE_MAX_S / 3600:.0f} h cap")
        return False, f"job {job} is running"
    if state == "gone":
        if age > LOCK_JOB_GONE_GRACE_S:
            return True, f"{h:.1f} h old; {gone}"
        return False, (f"{gone} but the lock is only {age:.0f} s old; "
                       f"inside the grace period")
    if text is None:
        label = "lock unreadable"
    elif job:
        label = f"job {job} state unknown"
    else:
        label = "no job id"
    if age > LOCK_STALE_S:
        return True, f"{h:.1f} h old; {label}"
    return False, label


def _read_lock(lock):
    """The lock file's text, or None if it is missing or unreadable."""
    try:
        with open(lock) as fh:
            return fh.read()
    except OSError:
        return None


def _claim_lock(lock, what):
    """Create the lock file and return the claim line, or raise
    FileExistsError if someone beat us.

    O_CREAT|O_EXCL rather than exists() then open(): the check-then-create
    version lets two processes that arrive together both proceed, which is the
    failure the lock exists to prevent.

    The line is `<pid> <YYYY-mm-ddTHH:MM:SS> <what> job=<SLURM_JOB_ID|none>`.
    The leading fields are what the publisher and the log reports have always
    read; `job=` is the trailing field the publisher already writes and parses.
    The returned line is this run's proof of ownership: `_release_lock` deletes
    the lock only while the file still holds exactly this text.
    """
    import time
    job = os.environ.get("SLURM_JOB_ID", "")
    line = (f"{os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%S')} {what} "
            f"job={job if job.isdigit() else 'none'}\n")
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        os.write(fd, line.encode())
    finally:
        os.close(fd)
    return line


def _remove_lock_if_unchanged(lock, expected):
    """Remove ``lock`` only while it still holds ``expected``.

    Returns ``"removed"``, ``"gone"`` (nothing there) or ``"changed"`` (it
    holds something else, and is left alone).  ``expected=None`` means the
    lock could not be read when it was judged, and matches only a lock that
    still cannot be.

    Read-then-unlink, so a release landing between the read and the unlink can
    still lose to another run: that needs a stale takeover and a fresh claim
    both inside the gap, and plain files give no atomic compare-and-remove.
    """
    current = _read_lock(lock)
    if current is None and not os.path.exists(lock):
        return "gone"
    if current != expected:
        return "changed"
    try:
        os.remove(lock)
    except FileNotFoundError:
        return "gone"
    return "removed"


def _release_lock(lock, claim):
    """Release the lock this run claimed as ``claim``; never anyone else's.

    The unconditional `os.remove` this replaces let a crashed run delete the
    lock a later run had taken from it (2026-12-31, jwst-gc-pipeline#953), so
    a third run found none and two builders wrote the same HiPS layers.  If
    the file no longer holds this run's claim it is left in place and the
    warning says whose it is.  Returns whether this run's lock was removed.
    """
    state = _remove_lock_if_unchanged(lock, claim)
    if state == "removed":
        return True
    ours = claim.strip()
    if state == "gone":
        print(f"WARNING: {lock} was already gone at release; this run's claim "
              f"was `{ours}`", flush=True)
        return False
    now = _read_lock(lock)
    if now is None:
        print(f"WARNING: not releasing {lock}: it no longer holds this run's "
              f"claim (`{ours}`) and cannot be read; leaving it in place",
              flush=True)
        return False
    job = lock_job_id(now)
    print(f"WARNING: not releasing {lock}: it no longer holds this run's "
          f"claim (`{ours}`); it belongs to another run (`{now.strip()}`, "
          f"job {job or 'unknown'}); leaving it in place", flush=True)
    return False


@contextlib.contextmanager
def coadd_lock(what, wait=True, poll=60, timeout=6 * 3600):
    """Hold .auto.lock for the duration, or wait for whoever has it.

    Every writer of a coadd has to take this: --auto has always taken it, and
    a manual --coadd that ignored it raced the cron and produced a coadd with a
    sixth of its tiles and a zero exit status.

    Released in a finally, because the other half of this pipeline's lock
    history is runs that left the file behind and starved the schedule -- but
    only if the file still holds this run's own claim (`_release_lock`).  A
    lock another run took from us is left for that run.
    """
    import time
    lock = f"{OUTDIR}/.auto.lock"
    os.makedirs(OUTDIR, exist_ok=True)
    waited = 0
    while os.path.exists(lock):
        age = time.time() - os.path.getmtime(lock)
        text = _read_lock(lock)
        stale, why = lock_staleness(text, age)
        if stale:
            print(f"stale lock ({why}); taking it")
            # the claim below is O_EXCL, so the stale file has to go first --
            # but only the one judged stale, not a newer claim that replaced it
            if _remove_lock_if_unchanged(lock, text) == "changed":
                continue                   # a new holder; judge that one
            break
        if not wait:
            raise RuntimeError(f"{lock} held ({age / 60:.0f} min; {why}); "
                               f"not starting {what}")
        if waited == 0:
            holder = text.strip() if text is not None else "unreadable"
            print(f"waiting for {lock} ({age / 60:.0f} min old; {holder}; "
                  f"{why}) before {what}", flush=True)
        time.sleep(poll)
        waited += poll
        if waited > timeout:
            raise RuntimeError(f"gave up waiting for {lock} after "
                               f"{timeout // 3600} h; not starting {what}")
    try:
        claim = _claim_lock(lock, what)
    except FileExistsError:
        # someone took it between our last look and now
        raise RuntimeError(f"{lock} was taken while we waited; "
                           f"not starting {what}")
    try:
        yield
    finally:
        _release_lock(lock, claim)


def unreadable_layers(layers):
    """Which of these HiPS directories coadd_hips would fail to read.

    coadd_hips opens every layer's properties before it writes anything, so
    this is the check that has to happen before the output is removed.

    A layer mid-build looks exactly like one that failed halfway:
    reproject_to_hips writes the tiles first and properties last.  Both are
    reported the same way, because from here they are the same thing -- a
    directory that is not yet a HiPS.
    """
    out = []
    for L in layers:
        if not os.path.exists(os.path.join(L, "properties")):
            out.append(f"{os.path.basename(L)}: no properties")
        elif not os.path.isdir(os.path.join(L, "Norder3")):
            out.append(f"{os.path.basename(L)}: no Norder3")
    return out


def coadd_layer_glob(miri=False, bgmatch=False, stretch=DEFAULT_STRETCH,
                     residual=False, mono=None, satmask=False):
    """Per-observation HiPS directories on disk for one coadd flavour.

    Name match only: no retiring, no inventory check.  cmd_coadd retires the
    superseded ones from this list; cmd_auto only asks whether it is empty.
    """
    tail = layer_tail(miri, bgmatch, stretch, residual, mono=mono,
                      satmask=satmask)
    layers = sorted(glob.glob(f"{OUTDIR}/GCTreasury_*{tail}"))
    if miri and not bgmatch:
        # the plain glob also matches the _bgmatch layers; keep them apart
        layers = [L for L in layers if "_bgmatch_hips" not in L]
    if not miri and not mono and stretch == DEFAULT_STRETCH:
        # ...and the default NIRCam glob would otherwise swallow every other
        # flavour, since their names only differ by a suffix
        for other in STRETCHES:
            if other != DEFAULT_STRETCH:
                layers = [L for L in layers if f"_{other}_hips" not in L]
    return layers


def cmd_coadd(miri=False, bgmatch=False, full=False, stretch=DEFAULT_STRETCH,
              residual=False, mono=None, satmask=False):
    """Coadd every per-observation HiPS into one growing mosaic.

    NIRCam and MIRI are coadded separately: the two point at different sky and
    coadd_hips paints last-wins, so mixing them would let whichever came last
    overwrite the other wherever they happen to touch.  Residual layers are
    coadded into their own mosaics for the same reason, and each `mono`
    filter's grey residual layers into one more.
    """
    from reproject.hips import coadd_hips
    if satmask and (miri or mono or not residual):
        raise ValueError("satmask layers exist for the NIRCam residual RGB only")
    if not miri and not mono:
        check_residual_stretch(stretch, residual)
    tail = layer_tail(miri, bgmatch, stretch, residual, mono=mono,
                      satmask=satmask)
    layers = coadd_layer_glob(miri=miri, bgmatch=bgmatch, stretch=stretch,
                              residual=residual, mono=mono, satmask=satmask)
    # Retire layers whose source is no longer current -- chiefly the per-module
    # halves once a -merged mosaic supersedes them.  Renamed, never deleted.
    if mono:
        active = set(find_residual_i2d(mono))
    elif miri:
        active = set((find_residual_i2d if residual else find_i2d)(MIRI_FILTER))
    else:
        active = set(inventory(residual=residual)[1])
    keep = []
    for L in layers:
        b = os.path.basename(L)
        key = b[len("GCTreasury_"):-len(tail)]
        if key in active:
            keep.append(L)
        else:
            dest = L + "_superseded"
            shutil.rmtree(dest, ignore_errors=True)
            shutil.move(L, dest)
            print(f"  retired {b} (superseded)")
    layers = keep
    if not layers:
        print(f"no per-observation {'MIRI ' if miri else ''}HiPS to coadd")
        return 1
    if mono:
        out = f"{OUTDIR}/{mono_coadd_name_for(mono)}"
    elif miri:
        out = f"{OUTDIR}/{miri_coadd_name_for(bgmatch, residual)}"
    else:
        # suffix goes BEFORE _hips, matching jwst_gc_treasury_miri_bgmatch_hips
        out = f"{OUTDIR}/{coadd_name_for(stretch, residual=residual, satmask=satmask)}"

    from jwst_rgb.incremental_coadd import (
        backfill_manifest_files, hardlink_tree, merge_layer, order_layers,
        plan_coadd, recover_interrupted_swap, retile_coadd, save_manifest,
        set_hips_order, stamp_identity, stamp_release_date)
    from jwst_rgb.landing_page import patch_hips_dir

    # A kill between the two renames of a swap leaves no `out` at all; put it
    # back before plan_coadd calls that "no existing coadd" and the rebuild
    # deletes both trees.
    recovered = recover_interrupted_swap(out)
    if recovered:
        print(f"  recovered {os.path.basename(out)}: {recovered}")

    # Paint in the order the existing coadd already used, with layers it has
    # never seen at the end.  The glob above is obsid-sorted, and a new tile
    # almost always sorts into the middle of that, which plan_coadd has to call
    # an insertion and rebuild from scratch.  See order_layers.
    layers = order_layers(out, layers)

    if full:
        action, new_layers, reason, affected = (
            "rebuild", layers, "--full requested", None)
    else:
        action, new_layers, reason, affected = plan_coadd(out, layers)
    print(f"coadd plan: {action} ({reason})")

    if action == "none":
        from jwst_rgb.incremental_coadd import touch_manifest
        # a manifest from before tile lists were recorded: take them from disk
        # now, while every layer still matches its fingerprint
        if backfill_manifest_files(out, layers):
            print("  recorded tile lists in the manifest")
        touch_manifest(out)
        return 0

    # Read what the inputs must provide before touching what we have.
    # coadd_hips opens every layer's properties as its first act, and a layer
    # killed mid-write has tiles but no properties, so appending or retiling it
    # would merge a partial layer just as a rebuild would fail on it.
    unreadable = unreadable_layers(layers)
    if unreadable:
        print(f"NOT updating {os.path.basename(out)}: "
              f"{len(unreadable)} input layer(s) are not readable")
        for u in unreadable:
            print(f"  {u}")
        # A layer mid-build looks exactly like one that failed halfway:
        # reproject_to_hips writes the tiles first and properties last.
        print("  a layer being written looks like this too; "
              "the next run picks it up")
        return 1

    if action in ("append", "retile"):
        # Clone by hardlink and merge only what changed.  merge_layer and
        # retile_coadd write through a temp file + os.replace, so the tiles
        # shared with the previous coadd are never mutated in place.
        stage = out + ".new"
        shutil.rmtree(stage, ignore_errors=True)
        hardlink_tree(out, stage)
        if action == "append":
            total_c = total_x = 0
            for L in new_layers:
                c, x = merge_layer(L, stage)
                total_c += c
                total_x += x
                print(f"  + {os.path.basename(L)}: {c} copied, {x} composited")
            summary = (f"+{total_c} tiles copied, {total_x} composited")
        else:
            workers = int(os.environ.get("TREASURY_COADD_WORKERS", "1"))
            total_c, total_x, total_r = retile_coadd(
                stage, layers, affected, workers=workers)
            print(f"  retiled {len(affected)} tiles: {total_c} copied, "
                  f"{total_x} composited, {total_r} removed")
            summary = (f"{len(affected)} tiles retiled: {total_c} copied, "
                       f"{total_x} composited, {total_r} removed")
        set_union_view(stage, layers)
        # the hardlinked properties carry the first layer's order; a layer
        # re-rendered deeper must not be truncated
        print(f"  hips_order -> {set_hips_order(stage, layers)}")
        # without this the appended coadd keeps the first layer's date and
        # publish_hips_layers.py never ships it
        print(f"  hips_release_date -> {stamp_release_date(stage)}")
        # ...and without this it keeps the first layer's obs_title and
        # creator_did, so the mosaic and that single field are one dataset
        print("  identity -> {} / {}".format(
            *stamp_identity(stage, os.path.basename(out))))
        patch_hips_dir(stage)
        # Last: recover_interrupted_swap and coadd_repair_reason read a
        # manifest as "this build finished".
        save_manifest(stage, layers)
        old_dir = out + ".old"
        shutil.rmtree(old_dir, ignore_errors=True)
        os.rename(out, old_dir)
        os.replace(stage, out)
        shutil.rmtree(old_dir, ignore_errors=True)
        print(f"done: {out} ({summary}; a full rebuild would have touched "
              f"{sum(_tile_count(L) for L in layers)})")
        return 0

    # Build beside the live coadd and swap at the end, as the append branch
    # does.  Removing `out` first meant a kill (8 h --auto wall, a lock
    # takeover -- job-based, with a 10 h age fallback -- OOM) anywhere in the
    # build left a directory of Norder* tiles
    # with no properties, which publish_hips_layers.py skips and, until
    # coadd_needs_repair, nothing rebuilt.  Now a killed build leaves only
    # `.new`, and the previous complete coadd stays live.
    stage = out + ".new"
    old_dir = out + ".old"
    shutil.rmtree(stage, ignore_errors=True)    # coadd_hips needs it absent
    shutil.rmtree(old_dir, ignore_errors=True)
    print(f"coadding {len(layers)} observation HiPS -> {out}")
    for L in layers:
        print(f"  {os.path.basename(L)}")
    coadd_hips(layers, stage)
    patch_hips_dir(stage)
    set_union_view(stage, layers)
    print(f"  hips_release_date -> {stamp_release_date(stage)}")
    # coadd_hips copied the first layer's identity; name it for the mosaic
    print("  identity -> {} / {}".format(
        *stamp_identity(stage, os.path.basename(out))))
    save_manifest(stage, layers)    # last: see the append branch
    if os.path.exists(out):
        os.rename(out, old_dir)
    os.replace(stage, out)
    shutil.rmtree(old_dir, ignore_errors=True)
    print(f"done: {out}")
    return 0


def _tile_count(directory, tile_format="png"):
    n = 0
    for _, _, filenames in os.walk(directory):
        n += sum(1 for f in filenames if f.endswith("." + tile_format))
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true",
                    help="report what data exists and exit")
    ap.add_argument("--obs", help="build one observation, e.g. o135")
    ap.add_argument("--all", action="store_true",
                    help="build every observation complete in all filters")
    ap.add_argument("--coadd", action="store_true",
                    help="rebuild the combined mosaic from per-observation HiPS")
    ap.add_argument("--miri", action="store_true",
                    help="with --coadd, rebuild the MIRI mosaic instead")
    ap.add_argument("--bgmatch", action="store_true",
                    help="with --coadd --miri, rebuild the background-matched "
                         "MIRI mosaic instead of the plain one")
    ap.add_argument("--nircam-match", action="store_true",
                    help="measure NIRCam background offsets and shared cuts "
                         "per filter, for the bgmatch flavour.  With "
                         "--residual, measure offsets only, on the "
                         "star-subtracted mosaics, into "
                         f"{os.path.basename(NIRCAM_RESIDUAL_MATCH_JSON)} "
                         "for the residual bgmatch flavour.  Exit 1 after "
                         "the log line \"nothing written; <table> is "
                         "unchanged\" means a filter had fewer than two "
                         "settled mosaics, or none that overlap; rerun "
                         "later.  Exit 1 after a traceback is an error; "
                         "read it before rerunning")
    ap.add_argument("--miri-match", action="store_true",
                    help="measure MIRI background offsets + shared stretch")
    ap.add_argument("--auto", action="store_true",
                    help="build anything new or stale, then recoadd (for cron)")
    ap.add_argument("--publish", action="store_true",
                    help="with --auto, also install into the avm_images web tree")
    ap.add_argument("--avm", choices=("raw", "rot180"), default="raw",
                    help="AVM form; raw is the documented path (default)")
    ap.add_argument("--full-coadd", action="store_true",
                    help="force a full coadd rebuild instead of appending new "
                         "layers to the existing one")
    ap.add_argument("--stretch", choices=sorted(STRETCHES), default=None,
                    help="rendering flavour: pct = per-image percentiles "
                         "(default, historical name), vminmax = one fixed pair "
                         "of cuts in MJy/sr for every image.  With --residual "
                         f"the default is {RESIDUAL_STRETCHES[0]} and only "
                         f"{', '.join(RESIDUAL_STRETCHES)} are allowed; "
                         "--residual --stretch bgmatch needs "
                         "--nircam-match --residual first")
    ap.add_argument("--residual", action="store_true",
                    help="build from the star-subtracted DAOPHOT residual "
                         "mosaics instead of the images (--obs/--all/--miri/"
                         "--coadd), or with --nircam-match solve the "
                         "residual bgmatch offsets")
    ap.add_argument("--mask-satstar-cores", action="store_true",
                    help="with --residual and --obs/--all (or --coadd): hide "
                         "the accepted saturated-star cores of the F212N and "
                         "F480M residuals in the RENDERED layer only (display "
                         "mask; no FITS is written or changed), into its own "
                         "residual_satmask layers.  Never taken by --auto; "
                         "off by default")
    ap.add_argument("--mono", choices=MONO_FILTERS,
                    help="build (--obs/--all) or coadd (--coadd) the "
                         "monochrome star-subtracted layers of one NIRCam "
                         "filter")
    ap.add_argument("--budget-hours", type=float, default=DEFAULT_BUILD_BUDGET_H,
                    help="with --auto, stop starting builds after this many "
                         f"hours (default {DEFAULT_BUILD_BUDGET_H}); the rest "
                         "wait for the next tick")
    ap.add_argument("--no-hips", action="store_true", help="png only")
    a = ap.parse_args()
    if a.stretch is None:
        a.stretch = RESIDUAL_STRETCHES[0] if a.residual else DEFAULT_STRETCH
    if a.residual and not a.miri:
        # fail before any lock is taken or any file is touched
        try:
            check_residual_stretch(a.stretch, a.residual)
        except ValueError as e:
            ap.error(str(e))
    if a.residual and a.bgmatch:
        # --bgmatch picks the MIRI flavour; the NIRCam one is a --stretch
        ap.error("--residual has no MIRI bgmatch flavour; the NIRCam "
                 "residual bgmatch layer is --residual --stretch bgmatch")
    if a.residual and a.miri_match:
        ap.error("--miri-match solves on the images only; the residual "
                 "match is --nircam-match --residual")
    if a.mono and (a.miri or a.bgmatch or a.residual):
        ap.error("--mono is always star-subtracted NIRCam; it takes none of "
                 "--miri, --bgmatch, --residual")
    if a.mask_satstar_cores:
        if not a.residual:
            ap.error("--mask-satstar-cores masks the star-subtracted "
                     "mosaics; it needs --residual")
        if (a.miri or a.mono or a.auto or a.list or a.nircam_match
                or a.miri_match or a.publish):
            ap.error("--mask-satstar-cores only goes with --residual and "
                     "--obs/--all or --coadd (not --miri, --mono, --auto, "
                     "--publish, --list or the match solves)")

    if a.list:
        return cmd_list()
    if a.nircam_match:
        # two tables, never one written in place of the other
        return cmd_nircam_residual_match() if a.residual else cmd_nircam_match()
    if a.miri_match:
        return cmd_miri_match()
    if a.auto:
        return cmd_auto(publish=a.publish, budget_hours=a.budget_hours)
    if a.coadd:
        # cmd_auto holds the lock around its own recoadds, so this is taken
        # here rather than inside cmd_coadd, which both paths call.
        what = (f"--coadd mono {a.mono}" if a.mono else
                f"--coadd {'miri' if a.miri else a.stretch}"
                f"{' residual' if a.residual else ''}"
                f"{' satmask' if a.mask_satstar_cores else ''}")
        with coadd_lock(what):
            return cmd_coadd(miri=a.miri, bgmatch=a.bgmatch, full=a.full_coadd,
                             stretch=a.stretch, residual=a.residual,
                             mono=a.mono, satmask=a.mask_satstar_cores)

    if a.mono:
        res = find_residual_i2d(a.mono)
        targets = [a.obs] if a.obs else sorted(res)
        missing = [o for o in targets if o not in res]
        if missing:
            print(f"no final-stage {a.mono.upper()} residual mosaic for: "
                  f"{', '.join(missing)}")
            return 1
        for o in targets:
            png, hd = build_mono_obs(o, a.mono, hips=not a.no_hips)
            if hd:
                check_orientation(hd, res[o])
        return 0

    if a.miri:
        # MIRI is one filter and its own set of layers, so it has its own
        # inventory and its own builder.  Selecting a single field matters for
        # the background-matched flavour: a fresh solve invalidates all 34, and
        # serially that is most of a day.
        miri = (find_residual_i2d if a.residual else find_i2d)(MIRI_FILTER)
        targets = [a.obs] if a.obs else sorted(miri)
        missing = [o for o in targets if o not in miri]
        if missing:
            print(f"no MIRI {MIRI_FILTER.upper()} "
                  f"{'final-stage residual ' if a.residual else ''}mosaic for: "
                  f"{', '.join(missing)}")
            return 1
        for o in targets:
            png, hd = build_miri_obs(o, bgmatch=a.bgmatch,
                                     hips=not a.no_hips, residual=a.residual)
            if hd:
                check_orientation(hd, miri[o])
        return 0

    inv, obs = inventory(residual=a.residual)
    targets = ([a.obs] if a.obs else
               [o for o in obs if all(o in inv[f] for f in FILTERS)])
    if not targets:
        print(f"nothing to build: no observation has "
              f"{'a final-stage residual' if a.residual else 'i2d'} "
              f"in every filter yet")
        return 1
    for o in targets:
        png, hd = build_obs(o, avm_mode=a.avm, hips=not a.no_hips,
                            stretch=a.stretch, residual=a.residual,
                            satmask=a.mask_satstar_cores)
        if hd:
            check_orientation(hd, inv[TARGET_FILTER][o])
    return 0


if __name__ == "__main__":
    sys.exit(main())
