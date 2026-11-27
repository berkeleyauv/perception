"""Create blur and color-cast variants of Slalom images for detector tuning.

The source dataset is never modified. YOLO labels are copied beside each
generated image because these augmentations do not change image geometry.

Example:
    python -m perception.tasks.slalom.augment_data \
        --input "Slalom Task" --output "Slalom Task Augmented"
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def augment_image(image: np.ndarray) -> dict[str, np.ndarray]:
    """Return deterministic blur and underwater color-cast variants."""
    variants: dict[str, np.ndarray] = {}
    for name, sigma in (("blur_light", 0.7), ("blur_strong", 1.4)):
        variants[name] = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)

    source = image.astype(np.float32)
    color_variants = {
        # OpenCV channel order is BGR. These simulate common depth-related
        # casts without relying on the pipe remaining visibly red.
        "blue_cast": ((1.08, 1.02, 0.78), 2.0),
        "red_attenuation": ((1.03, 0.98, 0.58), -2.0),
        "warm_cast": ((0.94, 1.00, 1.08), 1.0),
        "low_contrast": ((0.88, 0.88, 0.88), 10.0),
    }
    for name, (gains, offset) in color_variants.items():
        transformed = source * np.asarray(gains, dtype=np.float32) + offset
        variants[name] = np.clip(transformed, 0, 255).astype(np.uint8)

    return variants


def _label_path_for(image_path: Path, input_root: Path) -> Path | None:
    """Find the matching YOLO label for common images/labels layouts."""
    relative = image_path.relative_to(input_root)
    parts = list(relative.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        label_path = input_root.joinpath(*parts).with_suffix(".txt")
    else:
        label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
        if not label_path.is_file():
            label_path = image_path.with_suffix(".txt")
    return label_path if label_path.is_file() else None


def augment_dataset(
    input_path: Path, output_dir: Path, include_originals: bool = True
) -> int:
    """Write image variants and any matching labels; return image count."""
    input_path = input_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path == output_dir or input_path in output_dir.parents:
        raise ValueError("Output directory must not be inside the input path")

    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {input_path.suffix}")
        image_paths = [input_path]
        input_root = input_path.parent
    else:
        input_root = input_path
        image_paths = sorted(
            path
            for path in input_root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
    if not image_paths:
        raise ValueError(f"No supported images found under {input_path}")

    count = 0
    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Skipping unreadable image: {image_path}")
            continue

        relative = image_path.relative_to(input_root)
        destination = output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        label_path = _label_path_for(image_path, input_root)

        generated: dict[str, np.ndarray] = {}
        if include_originals:
            generated["original"] = image
        generated.update(augment_image(image))

        for suffix, variant in generated.items():
            output_image = destination.with_name(
                f"{destination.stem}__{suffix}{destination.suffix}"
            )
            if not cv2.imwrite(str(output_image), variant):
                raise OSError(f"Could not write image: {output_image}")
            if label_path is not None:
                if "images" in relative.parts:
                    label_parts = list(relative.parts)
                    label_parts[label_parts.index("images")] = "labels"
                    output_label = output_dir.joinpath(*label_parts).with_suffix(".txt")
                else:
                    output_label = output_dir / "labels" / f"{output_image.stem}.txt"
                output_label.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(label_path, output_label)
            count += 1

    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Image file or dataset folder")
    parser.add_argument("--output", required=True, type=Path, help="New output folder")
    parser.add_argument(
        "--no-originals",
        action="store_true",
        help="Write only augmented copies, not the unchanged source images",
    )
    args = parser.parse_args()

    count = augment_dataset(
        args.input, args.output, include_originals=not args.no_originals
    )
    print(f"Wrote {count} images to {args.output.expanduser().resolve()}")


if __name__ == "__main__":
    main()
