# Raycasting

Averages 2 retinal vessel images and subtracts the averages. DRIVE test set.

## Usage

```
Raycasting.exe <path1> <path2> <path3> <path4> <path5> [--fov <folder>]
```

- path1: folder with the PREDICTED BINARY masks (2 images)
- path2: folder with the matching GROUND-TRUTH masks (same 2 file names)
- path3: output, the AVERAGE PREDICTED image
- path4: output, the AVERAGE GT image
- path5: output, the SUBTRACTED MEAN image (average predicted minus average GT)
- --fov <folder>: optional folder with field-of-view masks (same file names).
  Each mask is multiplied by its FOV mask.

## Method (exact definition)

1. Load the 2 images from path1 and the 2 from path2, matched by file name.
   A missing name or a size difference stops the program with a clear error.
   Nothing is resized or guessed.
2. Binarize every mask (>0.5 after scaling to 0-1). With --fov, multiply each
   mask by its FOV mask.
3. VERSION A (main, ray casting / projection image): projection image of each
   mask with `skimage.transform.radon`, `theta = np.arange(180)`,
   `circle=False`, same settings for predicted and GT. Divide ALL projections
   by the maximum of the GT projections (one shared scale, no clipping).
   Average predicted = pixel-wise mean of the 2 predicted projections.
   Average GT = pixel-wise mean of the 2 GT projections. Subtracted mean
   image = |average predicted - average GT|. These go to path3, path4, path5.
4. VERSION B (plain binary masks, no ray casting): the same average and
   subtraction directly on the binary masks. Saved next to the Version A
   files with `_masks` added to each file name.
5. Saving: every output as a PNG with a colorbar (grayscale, same color range
   0-1 for predicted and GT), plus a 16-bit grayscale PNG (`_16bit` in the
   file name). For each subtracted image also a signed version (predicted
   minus GT, diverging colormap RdBu_r, centered at 0, range -1 to 1) with
   `_signed` in the file name. The spec said viridis for the figures; Arjun
   changed it to black and white on 2026-12-09. The signed figures stay
   diverging red/blue because their whole point is direction: red means
   predicted has more vessel, blue means GT has more.
6. Prints: file names used, array shapes, min/max of each output, mean
   absolute difference for both versions.

## Output files (one run writes 14)

Version A, written to the paths given on the command line:

- `average_predicted.png` (grayscale figure) + `average_predicted_16bit.png`
- `average_gt.png` (grayscale figure) + `average_gt_16bit.png`
- `subtracted.png` (grayscale figure) + `subtracted_16bit.png`
  + `subtracted_signed.png` (diverging figure)

Version B, same names with `_masks` added, e.g. `average_predicted_masks.png`,
`average_predicted_masks_16bit.png`, `subtracted_masks_signed.png`.

## Parameters

- Radon: `skimage.transform.radon`, theta 0 to 179 in 1 degree steps,
  `circle=False`.
- Normalization: one global maximum over both GT projections (see
  assumption 2).
- Binarize threshold: >0.5 after scaling to 0-1.
- Viridis figures: color range 0 to 1 for every figure. Signed figures:
  diverging, centered at 0, range -1 to 1, red = predicted has more vessel,
  blue = GT has more. (Figures are grayscale, not viridis: Arjun's call on
  2026-12-09, overriding the spec's viridis.)
- 16-bit PNGs: value = round(x * 65535), x in 0-1.
- Mask averages take only 0, 0.5, 1, so their 16-bit files take only
  0, 32768, 65535.

## Assumptions (the prompt left these open)

1. Implementation number: the task said implementation [NUMBER] with the
   number blank. The test run used implementation 6 (plain U-Net, the
   reference model for the series), test images 01 and 02.
2. Normalization: "the maximum of the GT projections" is read as one global
   maximum over both GT projections, so all four projections share one scale.
   In the test run that maximum is 252.02. (Per-pair normalization would give
   each image its own scale and the two averages would not be comparable.)
3. Prediction size: implementation 6 predictions are 512x512 raw masks and
   the GT is 584x565. The program refuses mismatched sizes, so for the test
   run the predictions were resized to GT size with PIL BILINEAR and
   threshold >127 first, the same method used for scoring in this project.
   The program itself never resizes.
4. FOV: when --fov is given, the FOV mask is applied to each mask, predicted
   and GT, exactly as the spec says.
5. File naming: Version B adds `_masks` before the extension
   (`average_predicted.png` -> `average_predicted_masks.png`); 16-bit files
   add `_16bit`; signed files add `_signed`.
6. Tests: `test_raycasting.py` runs first and stops with exit code 1 if any
   check fails. Nothing is delivered unless all tests pass.

## Test run (implementation 6, images 01 and 02)

All 27 checks in `test_raycasting.py` passed, each output checked against an
independent recomputation from the same inputs.

- Average of an image with itself equals that image, both versions
  (Version A max error 0.000008 from 16-bit rounding, Version B exact).
- GT vs GT gives an all-zero subtracted image, both versions, mean absolute
  difference 0.000000.
- Version A (projection): sinograms 826 x 180, mean absolute difference
  0.028096. Average predicted min 0.0000 max 0.5940; average GT min 0.0000
  max 0.6607; subtracted min 0.0000 max 0.1917.
- Version B (masks): masks 584 x 565, mean absolute difference 0.039737.
  Averages and subtracted span 0.0000 to 1.0000.
- With --fov: Version A mean absolute difference 0.027969.
- Error paths verified: missing name, size mismatch and missing FOV name
  all stop with a clear error and a non-zero exit code.

Test outputs are in `test_run/impl6_final/` (14 files).

## Building the .exe (Windows)

The .exe could NOT be built on this Linux machine: building a Windows .exe
needs Wine plus a Windows Python, and the Wine install was declined, so that
route was not used. The .py source is complete and tested.

Two ways to get Raycasting.exe:

1. GitHub Actions (automatic): every push to `main` builds the exe on
   Windows and publishes it on the v1.0.0 release of this repository.
   Download `Raycasting.exe` from the release.
2. On your own Windows PC, run `build_exe.bat` (or by hand):

```
pip install numpy scikit-image imageio matplotlib pyinstaller
pyinstaller --onefile --name Raycasting raycasting.py
```

The exe lands in `dist\Raycasting.exe`. Run it from a command prompt:

```
Raycasting.exe C:\pred C:\gt C:\out\average_predicted.png C:\out\average_gt.png C:\out\subtracted.png
```

## Requirements

Python 3.10+, numpy, scikit-image, imageio, matplotlib. PyInstaller only for
building the .exe.
