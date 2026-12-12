import os
import shutil
import numpy as np
from PIL import Image


class Converter_Class:
    """Batch DICOM-to-image converter, ground-truth mask collector, and organ-mask threshold extractor."""

    def __init__(
        self,
        parent_dir_prefix_local,
        parent_dir_suffix_local,
        conversion_format_local=".png",
        target_dir_local="",
        parent_dir_suffix_mask_local="",
        target_dir_mask_local="",
        mask_threshold_param_local=63,
    ):
        self.parent_dir_prefix = os.path.abspath(os.path.expanduser(parent_dir_prefix_local))
        self.parent_dir_suffix = parent_dir_suffix_local.strip("/\\")
        self.conversion_format = (
            conversion_format_local
            if conversion_format_local.startswith(".")
            else f".{conversion_format_local}"
        )
        self.target_directory = (
            os.path.abspath(os.path.expanduser(target_dir_local)) if target_dir_local else ""
        )
        self.parent_dir_suffix_mask = parent_dir_suffix_mask_local.strip("/\\")
        self.target_directory_mask = (
            os.path.abspath(os.path.expanduser(target_dir_mask_local))
            if target_dir_mask_local
            else ""
        )
        self.mask_threshold_param = int(mask_threshold_param_local)

    def _list_scans(self):
        if not os.path.isdir(self.parent_dir_prefix):
            raise FileNotFoundError(f"Parent scan directory not found: {self.parent_dir_prefix}")
        return sorted(
            s for s in os.listdir(self.parent_dir_prefix)
            if not s.startswith(".")
            and os.path.isdir(os.path.join(self.parent_dir_prefix, s))
        )

    def make_images(self, prefix_with_scan=False):
        """Convert all .dcm slices across scans into normalized 8-bit images."""
        os.makedirs(self.target_directory, exist_ok=True)
        converted_count = 0

        for each_scan in self._list_scans():
            scan_dir = os.path.join(self.parent_dir_prefix, each_scan, self.parent_dir_suffix)
            if not os.path.isdir(scan_dir):
                print(f"  [SKIP] Missing DICOM folder: {scan_dir}")
                continue
            print(f"[MRI-DICOM-BCDUNet] Converting scan '{each_scan}': {scan_dir}")
            converted_count += self.convert_single_directory(
                scan_dir, scan_prefix=each_scan if prefix_with_scan else ""
            )

        print(f"[MRI-DICOM-BCDUNet] Converted {converted_count} DICOM slice(s) -> {self.target_directory}")
        return converted_count

    def convert_single_directory(self, dicom_dir_path, scan_prefix=""):
        count = 0
        for fname in sorted(os.listdir(dicom_dir_path)):
            if fname.startswith(".") or not fname.lower().endswith(".dcm"):
                continue
            self.convert_single_file(os.path.join(dicom_dir_path, fname), scan_prefix=scan_prefix)
            count += 1
        return count

    def convert_single_file(self, dicom_file_path, scan_prefix=""):
        import pydicom

        base_name = os.path.basename(dicom_file_path)
        stem = os.path.splitext(base_name)[0]
        out_name = f"{scan_prefix}_{stem}{self.conversion_format}" if scan_prefix else f"{stem}{self.conversion_format}"
        out_path = os.path.join(self.target_directory, out_name)

        dicom_image = pydicom.dcmread(dicom_file_path)
        pixel_array = dicom_image.pixel_array.astype(float)
        clipped = np.maximum(pixel_array, 0.0)
        max_val = float(clipped.max())
        scaled = (clipped / max_val) * 255.0 if max_val > 0.0 else clipped
        img_uint8 = np.uint8(np.clip(scaled, 0, 255))

        Image.fromarray(img_uint8).save(out_path)
        return out_path

    def make_masks(self, prefix_with_scan=False):
        """Copy ground-truth mask images across scans into target_directory_mask."""
        os.makedirs(self.target_directory_mask, exist_ok=True)
        copied_count = 0

        for each_scan in self._list_scans():
            mask_dir = os.path.join(self.parent_dir_prefix, each_scan, self.parent_dir_suffix_mask)
            if not os.path.isdir(mask_dir):
                print(f"  [SKIP] Missing mask folder: {mask_dir}")
                continue
            print(f"[MRI-DICOM-BCDUNet] Copying masks from scan '{each_scan}': {mask_dir}")
            for fname in sorted(os.listdir(mask_dir)):
                if fname.startswith(".") or not os.path.isfile(os.path.join(mask_dir, fname)):
                    continue
                out_name = f"{each_scan}_{fname}" if prefix_with_scan else fname
                shutil.copy2(
                    os.path.join(mask_dir, fname),
                    os.path.join(self.target_directory_mask, out_name),
                )
                copied_count += 1

        print(f"[MRI-DICOM-BCDUNet] Copied {copied_count} mask file(s) -> {self.target_directory_mask}")
        return copied_count

    def make_organ_mask(self, output_dir=None):
        """Extract binary organ masks matching mask_threshold_param (e.g., 63 for CHAOS liver)."""
        dest_dir = os.path.abspath(os.path.expanduser(output_dir)) if output_dir else self.target_directory_mask
        os.makedirs(dest_dir, exist_ok=True)
        processed = 0

        for fname in sorted(os.listdir(self.target_directory_mask)):
            src_path = os.path.join(self.target_directory_mask, fname)
            if fname.startswith(".") or not os.path.isfile(src_path):
                continue
            arr = np.array(Image.open(src_path).convert("L"))
            binary_mask = ((arr == self.mask_threshold_param).astype(np.uint8)) * 255
            Image.fromarray(binary_mask).save(os.path.join(dest_dir, fname))
            processed += 1

        print(
            f"[MRI-DICOM-BCDUNet] Extracted {processed} binary organ mask(s) "
            f"(label={self.mask_threshold_param}) -> {dest_dir}"
        )
        return processed

    # Backward-compatible alias matching original method name
    def make_liver_mask(self, output_dir=None):
        return self.make_organ_mask(output_dir=output_dir)
