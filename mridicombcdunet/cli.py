import argparse
import sys
from mridicombcdunet import __version__
from mridicombcdunet.converter_class import Converter_Class


def build_parser():
    parser = argparse.ArgumentParser(
        prog="mridicombcdunet",
        description="MRI-DICOM-BCDUNet: Batch MRI DICOM converter, organ mask extractor, and DenseNet201-BCDUNet 2D CNN.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    p_conv = subparsers.add_parser("convert", help="Convert multi-scan DICOM directories into 8-bit PNG/JPEG images.")
    p_conv.add_argument("--scan-root", required=True, help="Root folder containing scan subdirectories.")
    p_conv.add_argument("--dicom-subpath", default="T2SPIR/DICOM_anon", help="Relative DICOM path inside each scan folder.")
    p_conv.add_argument("--output-dir", required=True, help="Target directory for converted images.")
    p_conv.add_argument("--format", default=".png", help="Output image extension (default: .png).")
    p_conv.add_argument("--prefix-scan", action="store_true", help="Prefix output filenames with scan folder ID.")

    p_mask = subparsers.add_parser("masks", help="Collect ground-truth masks and optionally extract a single organ label.")
    p_mask.add_argument("--scan-root", required=True, help="Root folder containing scan subdirectories.")
    p_mask.add_argument("--mask-subpath", default="T2SPIR/Ground", help="Relative mask path inside each scan folder.")
    p_mask.add_argument("--output-dir", required=True, help="Target directory for collected masks.")
    p_mask.add_argument("--prefix-scan", action="store_true", help="Prefix output filenames with scan folder ID.")
    p_mask.add_argument("--extract-label", type=int, default=None, help="Optional pixel label to binarize (e.g. 63 for CHAOS liver).")

    p_mod = subparsers.add_parser("model-summary", help="Build DenseNet201-BCDUNet and print Keras architecture summary.")
    p_mod.add_argument("--size", type=int, default=224, help="Input image height/width (default: 224).")
    p_mod.add_argument("--width", type=int, default=32, help="Base filter width (default: 32).")
    p_mod.add_argument("--problem-type", default="Classification", choices=["Classification", "Regression"])
    p_mod.add_argument("--classes", type=int, default=2, help="Output channel count (default: 2).")

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    if args.command == "convert":
        conv = Converter_Class(
            parent_dir_prefix_local=args.scan_root,
            parent_dir_suffix_local=args.dicom_subpath,
            conversion_format_local=args.format,
            target_dir_local=args.output_dir,
        )
        conv.make_images(prefix_with_scan=args.prefix_scan)
    elif args.command == "masks":
        conv = Converter_Class(
            parent_dir_prefix_local=args.scan_root,
            parent_dir_suffix_local="",
            parent_dir_suffix_mask_local=args.mask_subpath,
            target_dir_mask_local=args.output_dir,
            mask_threshold_param_local=args.extract_label if args.extract_label is not None else 63,
        )
        conv.make_masks(prefix_with_scan=args.prefix_scan)
        if args.extract_label is not None:
            conv.make_organ_mask()
    elif args.command == "model-summary":
        from mridicombcdunet.densenet_bcdunet import BCDUNet_with_Pretrained_Encoder
        model = BCDUNet_with_Pretrained_Encoder(
            args.size, args.size, args.width,
            problem_type=args.problem_type,
            output_nums=args.classes,
            ds=1, ae=0, lstm=1, dense_loop=3, is_transconv=True,
        ).DenseNet201_BCDUNet()
        model.summary()

    sys.exit(0)


if __name__ == "__main__":
    main()
