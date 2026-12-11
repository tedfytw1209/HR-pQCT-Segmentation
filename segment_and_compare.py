"""
Segment HR-pQCT AIMs with a trained U-Net and compare the result with the existing (e.g. Scanco) masks.

Expected layout (one scan per folder, as exported from the scanner):

    DATA_ROOT/<any sub-folders>/C0017887.AIM
                                C0017887_CORT_MASK.AIM   <- reference
                                C0017887_TRAB_MASK.AIM   <- reference

Outputs, in OUTPUT_DIR (the data folders are only read, never written):

    OUTPUT_DIR/<same sub-folders>/C0017887_CORT_MASK.AIM   predicted masks
    OUTPUT_DIR/<same sub-folders>/C0017887_TRAB_MASK.AIM
    OUTPUT_DIR/<same sub-folders>/C0017887_slice###_<why>.png  middle and worst slices
    OUTPUT_DIR/metrics.csv      one row per scan: Dice, Jaccard, Hausdorff / HD95 / mean surface distance,
                                volumes, mean areas and mean densities for cortical, trabecular and total
    OUTPUT_DIR/per_slice.csv    Dice and areas for every slice

Run it from the repository folder (the model is looked up in ./trained_models, as in segment.py):

    python segment_and_compare.py /N/project/QCT01/samples radius_tibia_final -o results/samples --cuda
"""

import argparse
import os
import re
import sys
import traceback
from timeit import default_timer as timer

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from torchvision.transforms import Compose

from dataset.HRpQCTAIMDataset import HRpQCTAIMDataset
from dataset.SamplePadder import SamplePadder
from dataset.SampleStandardizer import SampleStandardizer
from dataset.SampleToTensors import SampleToTensors
from models.UNet import UNet
from traintest.infer import infer
from utils.image_export import save_mask_as_AIM
from utils.postprocessing import postprocess_masks_iterative
from utils.segmentation_comparison import (
    COMPARTMENTS, compare_case, load_case, mask_paths, pick_slices, plot_slice_comparison
)

VERSION = "1.1"  # same as segment.py, written into the mask processing logs


def create_parser():
    parser = argparse.ArgumentParser(
        description="Segment HR-pQCT AIMs with the U-Net and compare with reference masks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("data_root", metavar="DIR", help="folder searched (recursively) for images")
    parser.add_argument("model_label", metavar="LABEL",
                        help="trained model name; ./trained_models/LABEL.pth and LABEL.yaml must exist")
    parser.add_argument("--output-dir", "-o", required=True, metavar="DIR",
                        help="where predicted masks, figures and CSVs are written")
    parser.add_argument("--name-regex", default=r"^C\d{7}\.AIM$", metavar="REGEX",
                        help="file names treated as images (case-insensitive); the default skips *_MASK.AIM etc.")
    parser.add_argument("--reference-dir", default=None, metavar="DIR",
                        help="take reference masks from here (same sub-folders) instead of next to each image")
    parser.add_argument("--compare-only", action="store_true",
                        help="do not segment; compare masks already in OUTPUT_DIR")
    parser.add_argument("--overwrite", action="store_true",
                        help="segment again even if predicted masks already exist in OUTPUT_DIR")
    parser.add_argument("--no-figures", action="store_true", help="skip the PNG slice figures")
    parser.add_argument("--limit", type=int, default=None, metavar="N", help="only process the first N images")
    parser.add_argument("--cuda", "-c", action="store_true", help="use the GPU")
    return parser


def find_images(root, name_regex):
    pattern = re.compile(name_regex, re.IGNORECASE)
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        found += [os.path.join(dirpath, f) for f in sorted(filenames) if pattern.match(f)]
    return found


def load_model(label, device):
    """Same as segment.py."""
    with open(os.path.join(".", "trained_models", f"{label}.yaml"), "r") as f:
        hparams = yaml.safe_load(f)
    model = UNet(hparams["input_channels"], hparams["output_channels"],
                 hparams["model_filters"], hparams["channels_per_group"], hparams["dropout"])
    model.float()
    model.to(device)
    state = torch.load(os.path.join(".", "trained_models", f"{label}.pth"), map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, hparams


def segment_image(image_file, out_dir, model, hparams, device):
    """Same steps as segment.py, for one image."""
    transforms = Compose([
        SamplePadder(2 ** (len(hparams["model_filters"]) - 1)),
        SampleStandardizer(hparams["min_density"], hparams["max_density"]),
        SampleToTensors(ohe=False),
    ])
    dataset = HRpQCTAIMDataset(os.path.dirname(image_file), os.path.basename(image_file),
                               transform=transforms, load_masks=False)
    image = next(iter(DataLoader(dataset, batch_size=1, shuffle=False)))
    image_name = os.path.splitext(image["name"][0])[0]
    image_data = image["image"][0, 0, :, :, :].cpu().detach().numpy()

    phi_peri, phi_endo = infer(
        None, model, device, image,
        {"num_adjacent_slices": (hparams["input_channels"] - 1) // 2},
        {"batch_size": 1, "shuffle": False},
    )
    cort_mask = (phi_peri < 0) * (phi_endo > 0)
    trab_mask = phi_endo < 0
    cort_mask, trab_mask = postprocess_masks_iterative(image_data, cort_mask, trab_mask, visualize=False)

    for mask, suffix, label in [(cort_mask, "CORT", "Cortical mask"), (trab_mask, "TRAB", "Trabecular mask")]:
        save_mask_as_AIM(
            os.path.join(out_dir, f"{image_name}_{suffix}_MASK.AIM"),
            mask,
            image["image_position"],
            image["image_position_original"],
            image["image_shape_original"],
            image["spacing"],
            image["origin"],
            image["processing_log"][0],
            label,
            "UNet with post-processing",
            VERSION,
        )


def print_summary(df):
    ok = df[df["error"].isna()] if "error" in df else df
    if ok.empty:
        return
    print("\n" + "=" * 72)
    print(f"Summary over {len(ok)} scan(s): mean (SD) [min - max]")
    for comp in COMPARTMENTS:
        for metric, fmt in [("dice", ".3f"), ("hd95_mm", ".3f"), ("msd_mm", ".3f"), ("volume_diff_pct", ".1f")]:
            col = f"{comp}_{metric}"
            if col in ok:
                v = ok[col].astype(float)
                print(f"  {col:<24} {v.mean():{fmt}} ({v.std():{fmt}}) [{v.min():{fmt}} - {v.max():{fmt}}]")
    print("=" * 72)


def main():
    args = create_parser().parse_args()
    data_root = os.path.abspath(args.data_root)
    os.makedirs(args.output_dir, exist_ok=True)

    images = find_images(data_root, args.name_regex)
    if args.limit:
        images = images[:args.limit]
    print(f"Found {len(images)} image(s) under {data_root}")
    if not images:
        sys.exit("Nothing to do. Check DIR and --name-regex.")

    model = hparams = device = None
    if not args.compare_only:
        device = torch.device("cuda" if (torch.cuda.is_available() and args.cuda) else "cpu")
        if args.cuda and not torch.cuda.is_available():
            print("WARNING: --cuda was set, but CUDA is not available; using the CPU")
        print(f"Loading model '{args.model_label}' on {device}")
        model, hparams = load_model(args.model_label, device)

    if not args.no_figures:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

    rows, slice_rows = [], []
    for i, image_file in enumerate(images, 1):
        case_id = os.path.relpath(os.path.dirname(image_file), data_root)
        stem = os.path.splitext(os.path.basename(image_file))[0]
        out_dir = os.path.join(args.output_dir, case_id)
        ref_dir = os.path.join(args.reference_dir, case_id) if args.reference_dir else os.path.dirname(image_file)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n[{i}/{len(images)}] {case_id}/{stem}")
        row = {"case_id": case_id, "image": stem, "image_file": image_file, "pred_dir": out_dir}

        try:
            preds = mask_paths(image_file, out_dir)
            have_preds = all(os.path.exists(p) for p in preds.values())
            if args.compare_only or (have_preds and not args.overwrite):
                if not have_preds:
                    raise FileNotFoundError(f"no predicted masks in {out_dir} (run without --compare-only)")
                print("- using existing predicted masks")
            else:
                print("- segmenting... ", end="", flush=True)
                t = timer()
                segment_image(image_file, out_dir, model, hparams, device)
                row["segment_seconds"] = round(timer() - t, 1)
                print(f"done ({row['segment_seconds']} s)")

            missing = [p for p in mask_paths(image_file, ref_dir).values() if not os.path.exists(p)]
            if missing:
                raise FileNotFoundError(f"reference mask(s) missing: {', '.join(missing)}")

            print("- comparing with reference... ", end="", flush=True)
            t = timer()
            case = load_case(image_file, out_dir, ref_dir)
            summary, per_slice = compare_case(case)
            row.update(summary)
            for r in per_slice:
                slice_rows.append({"case_id": case_id, "image": stem, **r})
            print(f"done ({timer() - t:.1f} s): Dice cort {summary['cort_dice']:.3f}, "
                  f"trab {summary['trab_dice']:.3f}, total {summary['total_dice']:.3f}")

            if not args.no_figures:
                for why, z in pick_slices(per_slice, case.density.shape[2]).items():
                    fig = plot_slice_comparison(case, z)
                    fig.savefig(os.path.join(out_dir, f"{stem}_slice{z:03d}_{why}.png"), dpi=110)
                    plt.close(fig)
            del case
        except Exception as e:  # keep going with the other scans
            row["error"] = f"{type(e).__name__}: {e}"
            print(f"\n  ERROR: {row['error']}")
            traceback.print_exc()

        rows.append(row)
        # rewrite the CSVs after every scan so partial results survive a crash or time limit
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.output_dir, "metrics.csv"), index=False)
        if slice_rows:
            pd.DataFrame(slice_rows).to_csv(os.path.join(args.output_dir, "per_slice.csv"), index=False)

    print_summary(pd.DataFrame(rows))
    print(f"\nResults written to {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
