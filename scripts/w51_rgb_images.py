from astropy.io import fits
import numpy as np
from astropy.visualization import simple_norm
import pylab as plt
from astropy import wcs
import os
from reproject import reproject_interp
import reproject
import PIL
import shutil
from astropy.wcs import WCS
import pyavm
from PIL import Image
from jwst_rgb.save_rgb import save_rgb as _save_rgb, fill_nan
from jwst_rgb.save_rgb import avm_for_saved_header


CURRENT_TARGET_FILTER_IS_MIRI = False


def png_transpose():
    """PIL transpose for the current target grid; the AVM must use the same one."""
    return Image.ROTATE_180 if CURRENT_TARGET_FILTER_IS_MIRI else None


def save_rgb(*args, **kwargs):
    kwargs.setdefault('transpose', png_transpose())
    kwargs.setdefault('alpha_only_edges', True)
    return _save_rgb(*args, **kwargs)


MIRI_FILTERNAMES = {'f560w', 'f770w', 'f1000w', 'f1280w', 'f2100w'}


image_filenames ={
    "f140m": "/orange/adamginsburg/jwst/w51/F140M/pipeline/jw06151-o001_t001_nircam_clear-f140m-merged_i2d.fits",
    "f182m": "/orange/adamginsburg/jwst/w51/F182M/pipeline/jw06151-o001_t001_nircam_clear-f182m-merged_i2d.fits",
    "f187n": "/orange/adamginsburg/jwst/w51/F187N/pipeline/jw06151-o001_t001_nircam_clear-f187n-merged_i2d.fits",
    "f210m": "/orange/adamginsburg/jwst/w51/F210M/pipeline/jw06151-o001_t001_nircam_clear-f210m-merged_i2d.fits",
    "f162m": "/orange/adamginsburg/jwst/w51//mastDownload/JWST/jw06151-o001_t003_nircam_f150w2-f162m/jw06151-o001_t003_nircam_f150w2-f162m_i2d.fits",
    "f335m": "/orange/adamginsburg/jwst/w51/F335M/pipeline/jw06151-o001_t001_nircam_clear-f335m-merged_i2d.fits",
    "f360m": "/orange/adamginsburg/jwst/w51/F360M/pipeline/jw06151-o001_t001_nircam_clear-f360m-merged_i2d.fits",
    "f405n": "/orange/adamginsburg/jwst/w51/F405N/pipeline/jw06151-o001_t001_nircam_clear-f405n-merged_i2d.fits",
    "f410m": "/orange/adamginsburg/jwst/w51/F410M/pipeline/jw06151-o001_t001_nircam_clear-f410m-merged_i2d.fits",
    "f480m": "/orange/adamginsburg/jwst/w51/F480M/pipeline/jw06151-o001_t001_nircam_clear-f480m-merged_i2d.fits",
    # 2026-03-18 note: MIRI images in subdirectory have saturation recovery disabled.
    "f1000w": "/orange/adamginsburg/jwst/w51/F1000W//jw06151-o002_t001_miri_f1000w_i2d.fits",
    "f1280w": "/orange/adamginsburg/jwst/w51/F1280W//jw06151-o002_t001_miri_f1280w_i2d.fits",
    "f2100w": "/orange/adamginsburg/jwst/w51/F2100W//jw06151-o002_t001_miri_f2100w_i2d.fits",
    "f560w": "/orange/adamginsburg/jwst/w51/F560W//jw06151-o002_t001_miri_f560w_i2d.fits",
    "f770w": "/orange/adamginsburg/jwst/w51/F770W//jw06151-o002_t001_miri_f770w_i2d.fits",
}
image_sub_filenames = {
    "f182m-f187n": "/orange/adamginsburg/jwst/w51/filter_subtractions/f182m_minus_f187n.fits",
    "f187n-f182m": "/orange/adamginsburg/jwst/w51/filter_subtractions/f187n_minus_f182m.fits",
    "f210m-f182m": "/orange/adamginsburg/jwst/w51/filter_subtractions/f210m_minus_f182m_unscaled.fits",
    # we don't have 212n....
    #"f210m-f212n": "/orange/adamginsburg/jwst/w51/filter_subtractions/f210m_minus_f212n.fits",
    #"f212n-f210m": "/orange/adamginsburg/jwst/w51/filter_subtractions/f212n_minus_f210m.fits",
    "f405n-f410m": "/orange/adamginsburg/jwst/w51/filter_subtractions/f405n_minus_f410m.fits",
    "f410m-f405n": "/orange/adamginsburg/jwst/w51/filter_subtractions/f410m_minus_f405n.fits",
    "f360m-f182m": "/orange/adamginsburg/jwst/w51/filter_subtractions/f360m_minus_f182m_unscaled.fits",
    "f360m-f405n": "/orange/adamginsburg/jwst/w51/filter_subtractions/f360m_minus_f405n.fits",
    "f405n-f360m": "/orange/adamginsburg/jwst/w51/filter_subtractions/f405n_minus_f360m.fits",
    "f480m-f360m": "/orange/adamginsburg/jwst/w51/filter_subtractions/f480m_minus_f360m_unscaled.fits",
    "f335m-f2100w": "/orange/adamginsburg/jwst/w51/filter_subtractions/f335_f2100_ratio.fits",
    "f770w-f2100w": "/orange/adamginsburg/jwst/w51/filter_subtractions/f770_f2100_ratio.fits",
    "f187n-f405n": "/orange/adamginsburg/jwst/w51/filter_subtractions/paa_bra_ratio_non_neg.fits",
    "f360m-f335m": "/orange/adamginsburg/jwst/w51/filter_subtractions/f360m_minus_f335m_scaled_BB.fits",
    "f335m-f480m": "/orange/adamginsburg/jwst/w51/filter_subtractions/f335_f480_ratio.fits",
    "f405n-f480m": "/orange/adamginsburg/jwst/w51/filter_subtractions/f405_f480_ratio.fits",
    "f335m-f405n": "/orange/adamginsburg/jwst/w51/filter_subtractions/f335_f405_ratio.fits",
    "f560w-f480m": "/orange/adamginsburg/jwst/w51/filter_subtractions/f560_f480_ratio.fits",
    "f140m_kuband": "/orange/adamginsburg/jwst/w51/filter_subtractions/f140m_kuband_ratio.fits",
    "f1280w-f2100w": "/orange/adamginsburg/jwst/w51/filter_subtractions/f1280_f2100_ratio.fits",
    "f335m-f2100w": "/orange/adamginsburg/jwst/w51/filter_subtractions/f335_f2100_ratio.fits",
    "f770w-f2100w": "/orange/adamginsburg/jwst/w51/filter_subtractions/f770_f2100_ratio.fits",
    "f335m-f560w": "/orange/adamginsburg/jwst/w51/filter_subtractions/f335_f560_ratio.fits",
    "f770w-f560w": "/orange/adamginsburg/jwst/w51/filter_subtractions/f770_f560_ratio.fits",
    "f182m-f162m": "/orange/adamginsburg/jwst/w51/filter_subtractions/f182m_minus_f162m_scaled_BB.fits",
    "f162m-f140m": "/orange/adamginsburg/jwst/w51/filter_subtractions/f162m_minus_f140m_scaled_BB.fits",
    "f480m-f360m": "/orange/adamginsburg/jwst/w51/filter_subtractions/f480m_minus_f360m_scaled_BB.fits",
}

custom_negative_thresholds = {
    'f2100w': -300,
    'f1280w': -50,
    'f1000w': -10,
    'f770w': -30,
    'f560w': -10,
}


def make_pngs(target_filter='f140m', new_basepath = '/orange/adamginsburg/jwst/w51/data_reprojected/'):
    global CURRENT_TARGET_FILTER_IS_MIRI
    CURRENT_TARGET_FILTER_IS_MIRI = target_filter in MIRI_FILTERNAMES
    transpose_mode = 'Image.ROTATE_180' if CURRENT_TARGET_FILTER_IS_MIRI else 'None'

    print(f"Making PNGs for {target_filter}")
    print(f"Transpose mode for target_filter={target_filter}: {transpose_mode}")

    png_path = f'/orange/adamginsburg/jwst/w51/pngs_{target_filter[1:-1]}'
    os.makedirs(png_path, exist_ok=True)
    tgt_header = fits.getheader(image_filenames[target_filter], ext=('SCI', 1))
    AVM = avm_for_saved_header(tgt_header, transpose=png_transpose())

    repr_image_filenames = {x: y.replace("i2d", f"i2d_reprj_{target_filter[:-1]}") for x,y in image_filenames.items()}
    repr_image_filenames = {x: (new_basepath+os.path.basename(y)) for x,y in repr_image_filenames.items()}
    repr_image_sub_filenames = {x: y.replace(".fits", f"reprj_{target_filter[:-1]}.fits") for x,y in image_sub_filenames.items()}
    repr_image_sub_filenames = {x: (new_basepath+os.path.basename(y)) for x,y in repr_image_sub_filenames.items()}


    alma_w51e2_3mm = '/orange/adamginsburg/w51/2017.1.00293.S/may2021_successful_imaging/w51e2.spw0thru19.14500.robust0.thr0.075mJy.mfs.I.startmod.selfcal7.image.tt0.pbcor.fits'
    alma_w51irs2_3mm = '/orange/adamginsburg/w51/2017.1.00293.S/may2021_successful_imaging/w51n.spw0thru19.14500.robust0.thr0.075mJy.mfs.I.startmod.selfcal7.image.tt0.pbcor.fits'
    alma_level = 8.4e-5

    alma_reproj_fn = f'/orange/adamginsburg/jwst/w51/data_reprojected/alma_w51_reprojected_jwst_{target_filter[:-1]}.fits'
    if os.path.exists(alma_reproj_fn):
        alma_w51_reprojected_jwst = fits.getdata(alma_reproj_fn)
    else:
        print(f"Reprojecting ALMA data to {alma_reproj_fn}")
        fh = fits.open(alma_w51e2_3mm)
        data = fh[0].data.squeeze()
        hdr = WCS(fh[0].header).celestial
        alma_w51e2_3mm_reprojected, footprint_e2 = reproject.reproject_interp((data, hdr), tgt_header)

        fh = fits.open(alma_w51irs2_3mm)
        data = fh[0].data.squeeze()
        hdr = WCS(fh[0].header).celestial
        alma_w51irs2_3mm_reprojected, footprint_irs2 = reproject.reproject_interp((data, hdr), tgt_header)

        alma_w51_reprojected_jwst = ((np.nan_to_num(alma_w51e2_3mm_reprojected) +
                                    np.nan_to_num(alma_w51irs2_3mm_reprojected)) /
                                    (footprint_e2 + footprint_irs2))
        del alma_w51e2_3mm_reprojected, alma_w51irs2_3mm_reprojected, footprint_e2, footprint_irs2
        fits.writeto(alma_reproj_fn, alma_w51_reprojected_jwst, tgt_header, overwrite=True)




    for filtername in image_filenames:
        if not os.path.exists(repr_image_filenames[filtername]):
            print(f"Reprojecting {filtername} {image_filenames[filtername]} to {repr_image_filenames[filtername]}")
            result,_ = reproject.reproject_interp(image_filenames[filtername], tgt_header, hdu_in='SCI')
            hdu = fits.PrimaryHDU(data=result, header=tgt_header)
            hdu.writeto(repr_image_filenames[filtername], overwrite=True)

    repr_image_nanfilled_filenames = {
        x: y.replace('.fits', '_nanfilled.fits')
        for x, y in repr_image_filenames.items()
    }
    repr_image_nanfilled_data = {}

    def get_nanfilled_image_data(filtername):
        if filtername in repr_image_nanfilled_data:
            return repr_image_nanfilled_data[filtername]

        nanfilled_file = repr_image_nanfilled_filenames[filtername]
        if os.path.exists(nanfilled_file):
            print(f"Loading cached nanfilled {filtername} from {nanfilled_file}")
            nanfilled_data = fits.getdata(nanfilled_file)
        else:
            print(f"Creating nanfilled cache for {filtername}: {nanfilled_file}")
            image_data = fits.getdata(repr_image_filenames[filtername])
            if filtername in MIRI_FILTERNAMES:
                nanfilled_data = fill_nan(image_data, big_island_threshold=10, bad_data_min_threshold=custom_negative_thresholds[filtername])
            else:
                nanfilled_data = fill_nan(image_data, bad_data_min_threshold=custom_negative_thresholds.get(filtername, 1e-5))
                fits.PrimaryHDU(data=nanfilled_data, header=tgt_header).writeto(nanfilled_file, overwrite=True)

        repr_image_nanfilled_data[filtername] = nanfilled_data
        return nanfilled_data

    print(repr_image_filenames)
    print(repr_image_sub_filenames)


    rgb = np.array([get_nanfilled_image_data('f2100w'),
                    get_nanfilled_image_data('f1280w'),
                    get_nanfilled_image_data('f770w')]).swapaxes(0,2).swapaxes(0,1)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_2100-1280-770.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_2100-1280-770_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)




    rgb = np.array([
        get_nanfilled_image_data('f210m'),
        get_nanfilled_image_data('f162m'),
        get_nanfilled_image_data('f140m')
    ]).swapaxes(0,2).swapaxes(0,1)


    print("Saving w51_RGB_210-162-140.png")
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)

    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_210-162-140.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_210-162-140_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)


    print("Saving w51_RGB_210-162-140_99.5.png")
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)

    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_210-162-140_99.5.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_210-162-140_99.5_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)

    print("Saving w51_RGB_210-162-140_99.95.png")
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='log', min_percent=1, max_percent=99.95)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='log', min_percent=1, max_percent=99.95)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='log', min_percent=1, max_percent=99.95)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)

    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_210-162-140_99.95.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_210-162-140_99.95_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)

    print("Saving w51_RGB_210-162-140_99.995.png")
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='log', min_percent=1, max_percent=99.995)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='log', min_percent=1, max_percent=99.995)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='log', min_percent=1, max_percent=99.995)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)

    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_210-162-140_99.995.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_210-162-140_99.995_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)


    print("Saving w51_RGB_210-162-140_carta.png")
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='log', vmin=0, vmax=223)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='log', vmin=0, vmax=121)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='log', vmin=0, vmax=85)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)

    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_210-162-140_carta.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_210-162-140_carta_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)



    rgb = np.array([
        get_nanfilled_image_data('f360m'),
        get_nanfilled_image_data('f335m'),
        get_nanfilled_image_data('f210m'),
    ]).swapaxes(0,2).swapaxes(0,1)


    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,0]),
                        simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,1]),
                        simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)


    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_360-335-210.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_360-335-210_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)




    rgb = np.array([get_nanfilled_image_data('f480m'),
                    get_nanfilled_image_data('f405n'),
                    get_nanfilled_image_data('f187n')]).swapaxes(0,2).swapaxes(0,1)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-405-187.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-405-187_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)

    rgb = np.array([get_nanfilled_image_data('f480m'),
                    get_nanfilled_image_data('f410m'),
                    get_nanfilled_image_data('f405n')]).swapaxes(0,2).swapaxes(0,1)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-410-405.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-410-405_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)




    rgb = np.array([get_nanfilled_image_data('f480m'),
                    get_nanfilled_image_data('f405n'),
                    get_nanfilled_image_data('f210m')]).swapaxes(0,2).swapaxes(0,1)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=97)(rgb[:,:,0]),
                        simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,1]),
                        simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-405-210_scaled.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-405-210_scaled_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)



    rgb = np.array([get_nanfilled_image_data('f480m'),
                    get_nanfilled_image_data('f405n'),
                    get_nanfilled_image_data('f187n')]).swapaxes(0,2).swapaxes(0,1)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=97)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-405-187_scaled.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-405-187_scaled_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)


    # flip 182 and 187 to make an analog to 480-410-405
    rgb = np.array([get_nanfilled_image_data('f210m'),
                    get_nanfilled_image_data('f182m'),
                    get_nanfilled_image_data('f187n')]).swapaxes(0,2).swapaxes(0,1)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_210-182-187.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_210-182-187_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)


    rgb = np.array([get_nanfilled_image_data('f480m'),
                    get_nanfilled_image_data('f335m'),
                    get_nanfilled_image_data('f187n')]).swapaxes(0,2).swapaxes(0,1)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-335-187.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-335-187_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)


    rgb = np.array([get_nanfilled_image_data('f480m'),
                    get_nanfilled_image_data('f405n'),
                    get_nanfilled_image_data('f335m')]).swapaxes(0,2).swapaxes(0,1)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-405-335.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-405-335_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)





    rgb = np.array([get_nanfilled_image_data('f480m'),
                    get_nanfilled_image_data('f360m'),
                    get_nanfilled_image_data('f335m')]).swapaxes(0,2).swapaxes(0,1)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-360-335.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-360-335_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)


    rgb = np.array([get_nanfilled_image_data('f2100w'),
                    get_nanfilled_image_data('f770w'),
                    get_nanfilled_image_data('f335m')]).swapaxes(0,2).swapaxes(0,1)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_2100-770-335_pah.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_2100-770-335_pah_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)





    # list of filters from long to short so it's in RGB order
    filternames = sorted(list(image_filenames.keys()),
                        key=lambda x: int(''.join(filter(str.isdigit, x))))[::-1]
    print(f"Sorted list of filters: {filternames}")


    for f1, f2, f3 in zip (filternames, filternames[1:], filternames[2:]):
        print(f1,f2,f3)
        rgb = np.array([
            get_nanfilled_image_data(f1),
            get_nanfilled_image_data(f2),
            get_nanfilled_image_data(f3),
        ]).swapaxes(0,2).swapaxes(0,1)
        rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                            simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                            simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)

        f1n, f2n, f3n = ''.join(filter(str.isdigit, f1)), ''.join(filter(str.isdigit, f2)), ''.join(filter(str.isdigit, f3))
        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}.png', avm=AVM, original_data=rgb)
        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)

        rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='log', min_percent=1.5, max_percent=99.5)(rgb[:,:,0]),
                            simple_norm(rgb[:,:,1], stretch='log', min_percent=1.5, max_percent=99.5)(rgb[:,:,1]),
                            simple_norm(rgb[:,:,2], stretch='log', min_percent=1.5, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)

        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}_log.png', avm=AVM, original_data=rgb)
        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}_log_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)

    for f1, f2, f3 in zip(filternames, filternames[2:], filternames[4:]):
        print(f"every-other: {f1},{f2},{f3}")
        rgb = np.array([
            get_nanfilled_image_data(f1),
            get_nanfilled_image_data(f2),
            get_nanfilled_image_data(f3),
        ]).swapaxes(0,2).swapaxes(0,1)
        rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                            simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                            simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)

        f1n, f2n, f3n = ''.join(filter(str.isdigit, f1)), ''.join(filter(str.isdigit, f2)), ''.join(filter(str.isdigit, f3))
        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}.png', avm=AVM, original_data=rgb)
        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)

        rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='log', min_percent=1.5, max_percent=99.5)(rgb[:,:,0]),
                            simple_norm(rgb[:,:,1], stretch='log', min_percent=1.5, max_percent=99.5)(rgb[:,:,1]),
                            simple_norm(rgb[:,:,2], stretch='log', min_percent=1.5, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)

        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}_log.png', avm=AVM, original_data=rgb)
        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}_log_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)

    filternames_adj_excluded = [ff for ff in filternames if ff not in ('f187n', 'f405n')]
    for f1, f2, f3 in zip(filternames_adj_excluded, filternames_adj_excluded[1:], filternames_adj_excluded[2:]):
        print(f"no-187n-405n: {f1},{f2},{f3}")
        rgb = np.array([
            get_nanfilled_image_data(f1),
            get_nanfilled_image_data(f2),
            get_nanfilled_image_data(f3),
        ]).swapaxes(0,2).swapaxes(0,1)
        rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                            simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                            simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)

        f1n, f2n, f3n = ''.join(filter(str.isdigit, f1)), ''.join(filter(str.isdigit, f2)), ''.join(filter(str.isdigit, f3))
        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}.png', avm=AVM, original_data=rgb)
        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)

        rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='log', min_percent=1.5, max_percent=99.5)(rgb[:,:,0]),
                            simple_norm(rgb[:,:,1], stretch='log', min_percent=1.5, max_percent=99.5)(rgb[:,:,1]),
                            simple_norm(rgb[:,:,2], stretch='log', min_percent=1.5, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)

        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}_log.png', avm=AVM, original_data=rgb)
        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}_log_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)




    for filtername in image_sub_filenames:
        if not os.path.exists(repr_image_sub_filenames[filtername]):
            print(f"Reprojecting {filtername} {image_sub_filenames[filtername]} to {repr_image_sub_filenames[filtername]}")
            result,_ = reproject.reproject_interp(image_sub_filenames[filtername], tgt_header, hdu_in='SCI')
            hdu = fits.PrimaryHDU(data=result, header=tgt_header)
            hdu.writeto(repr_image_sub_filenames[filtername], overwrite=True)


    rgb = np.array([fits.getdata(repr_image_sub_filenames['f405n-f410m']),
                    fits.getdata(repr_image_sub_filenames['f335m-f2100w']),
                    fits.getdata(repr_image_sub_filenames['f770w-f2100w'])]).swapaxes(0,2).swapaxes(0,1)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=0.1, max_percent=99.9)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=0.1, max_percent=99.9)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=0.1, max_percent=99.9)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_405m410-335r2100-770r2100.png', avm=AVM, original_data=rgb)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_405m410-335r2100-770r2100_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)


    filternames = sorted(list(image_sub_filenames.keys()),
                        key=lambda x: int(''.join(filter(str.isdigit, x))))[::-1]
    print(f"Sorted list of subtracted-filters: {filternames}")

    for f1, f2, f3 in zip (filternames, filternames[1:], filternames[2:]):
        print(f1,f2,f3, repr_image_sub_filenames[f1], repr_image_sub_filenames[f2], repr_image_sub_filenames[f3])
        rgb = np.array([
            fits.getdata(repr_image_sub_filenames[f1]),
            fits.getdata(repr_image_sub_filenames[f2]),
            fits.getdata(repr_image_sub_filenames[f3]),
        ]).swapaxes(0,2).swapaxes(0,1)
        rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                            simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                            simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)

        f1n, f2n, f3n = ''.join(filter(str.isdigit, f1)), ''.join(filter(str.isdigit, f2)), ''.join(filter(str.isdigit, f3))
        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}_sub.png', avm=AVM, original_data=rgb)
        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}_sub_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)

        rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='log', min_percent=1.0, max_percent=99.5)(rgb[:,:,0]),
                            simple_norm(rgb[:,:,1], stretch='log', min_percent=1.0, max_percent=99.5)(rgb[:,:,1]),
                            simple_norm(rgb[:,:,2], stretch='log', min_percent=1.0, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)

        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}_sub_log.png', avm=AVM, original_data=rgb)
        save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1n}-{f2n}-{f3n}_sub_log_alma.png', avm=AVM, alma_data=alma_w51_reprojected_jwst, alma_level=alma_level, original_data=rgb)





    # filternames_sub = list(image_sub_filenames.keys())[::-1]
    # for f1, f2, f3 in zip (filternames_sub, filternames_sub[1:], filternames_sub[2:]):
    #     print(f1,f2,f3)
    #     rgb = np.array([
    #         fits.getdata(repr480_image_sub_filenames[f1]),
    #         fits.getdata(repr480_image_sub_filenames[f2]),
    #         fits.getdata(repr480_image_sub_filenames[f3]),
    #     ]).swapaxes(0,2).swapaxes(0,1)
    #     rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,0]),
    #                            simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,1]),
    #                            simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    #
    #     save_rgb(rgb_scaled, f'{png_path}/w51_RGB_{f1}_{f2}_{f3}.png', avm=AVM)








    # rgb = np.array([fits.getdata(repr480_image_filenames['f480m']),
    #                 fits.getdata(repr480_image_sub_filenames['f405n-f410m']),
    #                 fits.getdata(repr480_image_sub_filenames['f187n-f182m'])]).swapaxes(0,2).swapaxes(0,1)
    # save_rgb(rgb/np.nanmedian(rgb), f'{png_path}/w51_RGB_480-405m410-187m182.png', avm=AVM)
    #



    # rgb = np.array([fits.getdata(repr480_image_filenames['f480m']),
    #                 fits.getdata(repr480_image_sub_filenames['f405n-f410m']),
    #                 fits.getdata(repr480_image_sub_filenames['f187n-f182m'])]).swapaxes(0,2).swapaxes(0,1)
    # rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=97)(rgb[:,:,0]),
    #                        simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,1]),
    #                        simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    # save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-405m410-187m182_scaled.png', avm=AVM)

    print(repr_image_filenames['f480m'], repr_image_sub_filenames['f405n-f410m'], repr_image_sub_filenames['f187n-f182m'])
    rgb = np.array([fits.getdata(repr_image_filenames['f480m']),
                    fits.getdata(repr_image_sub_filenames['f405n-f410m']),
                    fits.getdata(repr_image_sub_filenames['f187n-f182m'])]).swapaxes(0,2).swapaxes(0,1)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-405m410-187m182_scaled.png', avm=AVM, original_data=rgb)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='log', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='log', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='log', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480-405m410-187m182_log.png', avm=AVM, original_data=rgb)

    print(repr_image_sub_filenames['f335m-f2100w'], repr_image_sub_filenames['f480m-f360m'], repr_image_sub_filenames['f405n-f410m'])
    rgb = np.array([fits.getdata(repr_image_sub_filenames['f335m-f2100w']),
                    fits.getdata(repr_image_sub_filenames['f480m-f360m']),
                    fits.getdata(repr_image_sub_filenames['f405n-f410m'])]).swapaxes(0,2).swapaxes(0,1)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_335r2100-480m360-405m410_scaled.png', avm=AVM, original_data=rgb)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='log', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='log', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='log', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_335r2100-480m360-405m410_log.png', avm=AVM, original_data=rgb)

    print(repr_image_sub_filenames['f480m-f360m'], repr_image_sub_filenames['f410m-f405n'], repr_image_sub_filenames['f405n-f410m'])
    rgb = np.array([fits.getdata(repr_image_sub_filenames['f480m-f360m']),
                    fits.getdata(repr_image_sub_filenames['f410m-f405n']),
                    fits.getdata(repr_image_sub_filenames['f405n-f410m'])]).swapaxes(0,2).swapaxes(0,1)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480m360-410m405-405m410_scaled.png', avm=AVM, original_data=rgb)
    rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='log', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
                           simple_norm(rgb[:,:,1], stretch='log', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
                           simple_norm(rgb[:,:,2], stretch='log', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480m360-410m405-405m410_log.png', avm=AVM, original_data=rgb)

    # TODO: show 162m, 212n, and 480m
    # print(repr_image_sub_filenames['f480m-f360m'], repr_image_sub_filenames['f210m-f182m'], repr_image_sub_filenames['f162'])
    # rgb = np.array([fits.getdata(repr_image_sub_filenames['f480m-f360m']),
    #                 fits.getdata(repr_image_sub_filenames['f210m-f182m']),
    #                 fits.getdata(repr_image_sub_filenames['f405n-f410m'])]).swapaxes(0,2).swapaxes(0,1)
    # rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,0]),
    #                        simple_norm(rgb[:,:,1], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,1]),
    #                        simple_norm(rgb[:,:,2], stretch='asinh', min_percent=1, max_percent=99)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    # save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480m360-210m182-405m410_scaled.png', avm=AVM, original_data=rgb)
    # rgb_scaled = np.array([simple_norm(rgb[:,:,0], stretch='log', min_percent=1, max_percent=99.5)(rgb[:,:,0]),
    #                        simple_norm(rgb[:,:,1], stretch='log', min_percent=1, max_percent=99.5)(rgb[:,:,1]),
    #                        simple_norm(rgb[:,:,2], stretch='log', min_percent=1, max_percent=99.5)(rgb[:,:,2])]).swapaxes(0,2).swapaxes(0,1)
    # save_rgb(rgb_scaled, f'{png_path}/w51_RGB_480m360-210m182-405m410_log.png', avm=AVM, original_data=rgb)



def main():
    for target_filter in ('f480m',):# 'f2100w', 'f480m', 'f140m'):
        make_pngs(target_filter)

if __name__ == '__main__':
    pass
    main()
