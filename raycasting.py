#!/usr/bin/env python3
"""Raycasting: average 2 images and subtract the averages.

Usage:
    Raycasting.exe <path1> <path2> <path3> <path4> <path5> [--fov <folder>]

    path1: folder with the PREDICTED BINARY masks (2 images)
    path2: folder with the matching GROUND-TRUTH masks (same 2 file names)
    path3: output, the AVERAGE PREDICTED image
    path4: output, the AVERAGE GT image
    path5: output, the SUBTRACTED MEAN image (average predicted minus
           average GT)

Method:
    1. Load the 2 images from path1 and the 2 from path2, matched by file
       name. A missing name or a size difference stops the program with a
       clear error. Never resize or guess silently.
    2. Binarize every mask (>0.5 after scaling to 0-1). Optional argument
       --fov <folder> multiplies each mask by its field-of-view mask.
    3. VERSION A (main, ray casting / projection image): compute the
       projection image of each mask with skimage.transform.radon,
       theta = np.arange(180), circle=False, same settings for predicted
       and GT. Divide ALL projections by the maximum of the GT projections
       (shared scale, no clipping). Average predicted = pixel-wise mean of
       the 2 predicted projections. Average GT = pixel-wise mean of the 2
       GT projections. Subtracted mean image = |average predicted -
       average GT|. These go to path3, path4, path5.
    4. VERSION B (plain binary masks, no ray casting): the same average
       and subtraction directly on the binary masks. Saved next to the
       Version A files with "_masks" added to each file name.
    5. Saving: every output as PNG with a colorbar (grayscale, same color
       range for predicted and GT), plus a 16-bit grayscale PNG. For the
       subtracted image also save a signed version (predicted minus GT,
       diverging colormap, centered at 0) with "_signed" in the file name.
    6. Print: file names used, array shapes, min/max of each output, mean
       absolute difference for both versions.

Same settings are used for predicted and GT. No tuning.
"""

import argparse
import os
import sys

import imageio.v2 as imageio
import numpy as np

IMAGE_EXTENSIONS = (".png", ".gif", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")


def fail(message):
    """Stop with a clear error message on stderr and a non-zero exit."""
    print("ERROR: " + message, file=sys.stderr)
    sys.exit(1)


def list_images(folder):
    """Return the sorted image file names in a folder."""
    if not os.path.isdir(folder):
        fail("folder does not exist: " + folder)
    names = [n for n in sorted(os.listdir(folder))
             if n.lower().endswith(IMAGE_EXTENSIONS)]
    return names


def load_mask(path):
    """Load one mask file as a float array scaled to 0-1."""
    try:
        arr = imageio.imread(path)
    except Exception as exc:
        fail("cannot open image %s: %s" % (path, exc))
    arr = np.asarray(arr)
    if arr.ndim == 3:
        # RGB(A): standard luminance weights.
        arr = (0.299 * arr[..., 0] + 0.587 * arr[..., 1]
               + 0.114 * arr[..., 2])
    arr = arr.astype(np.float64)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return arr


def binarize(arr):
    """Binarize a mask scaled to 0-1 (>0.5)."""
    return (arr > 0.5).astype(np.float64)


def with_suffix(path, suffix):
    """Insert a suffix before the extension of a path."""
    base, ext = os.path.splitext(path)
    return base + suffix + (ext if ext else ".png")


def masks_path(path):
    """Version B path: the Version A path with _masks added to the name."""
    base, ext = os.path.splitext(path)
    return base + "_masks" + (ext if ext else ".png")


def save_png_16bit(arr01, path):
    """Save a 0-1 float array as a 16-bit grayscale PNG (0 to 65535)."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    out = np.round(np.clip(arr01, 0.0, 1.0) * 65535.0).astype(np.uint16)
    imageio.imwrite(path, out)


def save_gray_figure(arr01, path, title, label):
    """Save a 0-1 array as a grayscale figure PNG with a colorbar.

    Same color range for every such figure: 0 to 1.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fig, ax = plt.subplots()
    im = ax.imshow(arr01, cmap="gray", vmin=0.0, vmax=1.0)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, label=label)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_signed_figure(signed, path, label):
    """Save a signed -1 to 1 array as a diverging-colormap figure PNG.

    Red = predicted has more vessel, blue = GT has more. Centered at 0.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fig, ax = plt.subplots()
    im = ax.imshow(signed, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, label=label)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_version(avg_pred, avg_gt, subtracted, signed,
                 path_avg_pred, path_avg_gt, path_sub,
                 title_pred, title_gt, title_sub, signed_label):
    """Save one version: grayscale figures + 16-bit PNGs + signed figure."""
    save_gray_figure(avg_pred, path_avg_pred, title_pred,
                     "normalized value (0-1)")
    save_gray_figure(avg_gt, path_avg_gt, title_gt,
                     "normalized value (0-1)")
    save_gray_figure(subtracted, path_sub, title_sub,
                     "absolute difference (0-1)")
    save_png_16bit(avg_pred, with_suffix(path_avg_pred, "_16bit"))
    save_png_16bit(avg_gt, with_suffix(path_avg_gt, "_16bit"))
    save_png_16bit(subtracted, with_suffix(path_sub, "_16bit"))
    save_signed_figure(signed, with_suffix(path_sub, "_signed"), signed_label)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="Raycasting",
        description="Average 2 images and subtract the averages.",
    )
    parser.add_argument("path1",
                        help="folder with the PREDICTED BINARY masks (2 images)")
    parser.add_argument("path2",
                        help="folder with the matching GROUND-TRUTH masks (same 2 file names)")
    parser.add_argument("path3",
                        help="output, the AVERAGE PREDICTED image")
    parser.add_argument("path4",
                        help="output, the AVERAGE GT image")
    parser.add_argument("path5",
                        help="output, the SUBTRACTED MEAN image (average predicted minus average GT)")
    parser.add_argument("--fov", metavar="FOLDER", default=None,
                        help="folder with field-of-view masks (same file names); each mask is multiplied by its FOV mask")
    args = parser.parse_args(argv)

    # 1. Load the 2 images from each folder, matched by file name.
    pred_names = list_images(args.path1)
    gt_names = list_images(args.path2)
    if len(pred_names) != 2:
        fail("expected exactly 2 images in %s, found %d: %s"
             % (args.path1, len(pred_names), pred_names))
    if len(gt_names) != 2:
        fail("expected exactly 2 images in %s, found %d: %s"
             % (args.path2, len(gt_names), gt_names))
    missing = [n for n in pred_names if n not in gt_names]
    if missing:
        fail("names in %s missing from %s: %s"
             % (args.path1, args.path2, missing))
    extra = [n for n in gt_names if n not in pred_names]
    if extra:
        fail("names in %s have no matching prediction in %s: %s"
             % (args.path2, args.path1, extra))

    names = pred_names
    pred_masks = [load_mask(os.path.join(args.path1, n)) for n in names]
    gt_masks = [load_mask(os.path.join(args.path2, n)) for n in names]

    shapes = [m.shape for m in pred_masks + gt_masks]
    if len(set(shapes)) != 1:
        detail = ", ".join("%s %s" % (n, s) for n, s in zip(
            names + names, shapes))
        fail("sizes differ, stopping (no resizing): " + detail)
    shape = shapes[0]

    # 2. Binarize every mask (>0.5 after scaling to 0-1) and multiply by
    # the field-of-view mask when --fov is given.
    pred_bin = [binarize(m) for m in pred_masks]
    gt_bin = [binarize(m) for m in gt_masks]
    if args.fov is not None:
        fov_names = list_images(args.fov)
        missing_fov = [n for n in names if n not in fov_names]
        if missing_fov:
            fail("names missing from FOV folder %s: %s"
                 % (args.fov, missing_fov))
        fov_masks = [load_mask(os.path.join(args.fov, n)) for n in names]
        fov_shapes = [m.shape for m in fov_masks]
        if len(set(fov_shapes)) != 1 or fov_shapes[0] != shape:
            detail = ", ".join("%s %s" % (n, s) for n, s in zip(names, fov_shapes))
            fail("FOV mask sizes differ from the masks, stopping (no resizing): " + detail)
        fov_bin = [binarize(m) for m in fov_masks]
        pred_bin = [p * f for p, f in zip(pred_bin, fov_bin)]
        gt_bin = [g * f for g, f in zip(gt_bin, fov_bin)]

    # 3. VERSION A (main, ray casting / projection image).
    from skimage.transform import radon

    theta = np.arange(180)
    pred_proj = [radon(p, theta=theta, circle=False) for p in pred_bin]
    gt_proj = [radon(g, theta=theta, circle=False) for g in gt_bin]
    gmax = max(g.max() for g in gt_proj)
    if gmax == 0:
        fail("GT projections are all zero, cannot normalize")
    pred_proj = [p / gmax for p in pred_proj]
    gt_proj = [g / gmax for g in gt_proj]
    avg_pred_a = (pred_proj[0] + pred_proj[1]) / 2.0
    avg_gt_a = (gt_proj[0] + gt_proj[1]) / 2.0
    sub_a = np.abs(avg_pred_a - avg_gt_a)
    signed_a = avg_pred_a - avg_gt_a

    # 4. VERSION B (plain binary masks, no ray casting).
    avg_pred_b = (pred_bin[0] + pred_bin[1]) / 2.0
    avg_gt_b = (gt_bin[0] + gt_bin[1]) / 2.0
    sub_b = np.abs(avg_pred_b - avg_gt_b)
    signed_b = avg_pred_b - avg_gt_b

    # 5. Saving: every output as a grayscale PNG with a colorbar, plus a
    # 16-bit grayscale PNG; signed versions for the subtracted images.
    save_version(avg_pred_a, avg_gt_a, sub_a, signed_a,
                 args.path3, args.path4, args.path5,
                 "Average predicted projection",
                 "Average GT projection",
                 "Subtracted mean image (projection)",
                 "average predicted projection - average GT projection")
    save_version(avg_pred_b, avg_gt_b, sub_b, signed_b,
                 masks_path(args.path3), masks_path(args.path4),
                 masks_path(args.path5),
                 "Average predicted mask",
                 "Average GT mask",
                 "Subtracted mean image (masks)",
                 "average predicted - average GT")

    mad_a = float(np.mean(sub_a))
    mad_b = float(np.mean(sub_b))

    # 6. Print results for both versions.
    print("images used: " + ", ".join(names))
    print("mask shape: %d x %d (rows x cols)" % shape)
    print("normalization: divided all projections by GT projection max = %.4f" % gmax)
    print("VERSION A (projection):")
    print("  average predicted: shape %s, min %.4f, max %.4f"
          % (avg_pred_a.shape, float(avg_pred_a.min()), float(avg_pred_a.max())))
    print("  average GT: shape %s, min %.4f, max %.4f"
          % (avg_gt_a.shape, float(avg_gt_a.min()), float(avg_gt_a.max())))
    print("  subtracted mean image: shape %s, min %.4f, max %.4f"
          % (sub_a.shape, float(sub_a.min()), float(sub_a.max())))
    print("  mean absolute difference: %.6f" % mad_a)
    print("VERSION B (plain masks):")
    print("  average predicted: shape %s, min %.4f, max %.4f"
          % (avg_pred_b.shape, float(avg_pred_b.min()), float(avg_pred_b.max())))
    print("  average GT: shape %s, min %.4f, max %.4f"
          % (avg_gt_b.shape, float(avg_gt_b.min()), float(avg_gt_b.max())))
    print("  subtracted mean image: shape %s, min %.4f, max %.4f"
          % (sub_b.shape, float(sub_b.min()), float(sub_b.max())))
    print("  mean absolute difference: %.6f" % mad_b)
    print("wrote: " + args.path3)
    print("wrote: " + with_suffix(args.path3, "_16bit"))
    print("wrote: " + args.path4)
    print("wrote: " + with_suffix(args.path4, "_16bit"))
    print("wrote: " + args.path5)
    print("wrote: " + with_suffix(args.path5, "_16bit"))
    print("wrote: " + with_suffix(args.path5, "_signed"))
    print("wrote: " + masks_path(args.path3))
    print("wrote: " + with_suffix(masks_path(args.path3), "_16bit"))
    print("wrote: " + masks_path(args.path4))
    print("wrote: " + with_suffix(masks_path(args.path4), "_16bit"))
    print("wrote: " + masks_path(args.path5))
    print("wrote: " + with_suffix(masks_path(args.path5), "_16bit"))
    print("wrote: " + with_suffix(masks_path(args.path5), "_signed"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
