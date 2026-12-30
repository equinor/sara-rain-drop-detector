import json
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image


@dataclass(frozen=True)
class CocoImage:
    image_id: int
    file_name: str
    width: int
    height: int


@dataclass
class CocoDetectionSplit:
    read: Callable[[str], bytes]
    split: str
    manifest_sha256: str
    status: str
    total_images: int
    dataset_id: str | None
    dataset: dict[str, Any]
    images: dict[int, CocoImage]
    boxes_by_image: dict[int, list[tuple[float, float, float, float]]]
    category_id: int

    @classmethod
    def load(
        cls, read: Callable[[str, str | None], bytes], version: str, split: str
    ) -> "CocoDetectionSplit":
        prefix = f"{version}/dataset"
        manifest_bytes = read(f"{prefix}/manifest.json", None)
        manifest = json.loads(manifest_bytes)
        read_media = media_reader(read, manifest, version, split)
        path = f"annotations/instances_{split}.json"
        labels = read(f"{prefix}/{path}", None)
        coco_data, total_images = reviewed_split(labels, manifest, split)
        images, boxes_by_image, category_id = index_coco_detection_dataset(coco_data)
        return cls(
            read=read_media,
            split=split,
            manifest_sha256=sha256(manifest_bytes).hexdigest(),
            status=manifest["status"],
            total_images=total_images,
            dataset_id=manifest["dataset_id"],
            dataset=coco_data,
            images=images,
            boxes_by_image=boxes_by_image,
            category_id=category_id,
        )

    def read_image_bgr(self, image_id: int) -> NDArray[np.uint8]:
        entry = self.images[image_id]
        with Image.open(BytesIO(self.read(entry.file_name))) as image:
            if image.size != (entry.width, entry.height):
                raise ValueError(f"COCO dimensions do not match image {image_id}")
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            return rgb[:, :, ::-1].copy()

    def ground_truth_boxes(
        self, image_id: int
    ) -> list[tuple[float, float, float, float]]:
        return self.boxes_by_image.get(image_id, [])


def media_reader(
    read: Callable[[str, str | None], bytes], manifest: dict, version: str, split: str
) -> Callable[[str], bytes]:
    if (
        manifest.get("schema_version") != 2
        or manifest.get("media_root") != "container"
        or manifest.get("version") != version
        or split not in manifest.get("splits", {})
        or manifest.get("status") not in ("draft", "published")
    ):
        raise ValueError(
            "Expected a schema v2 container-relative dataset manifest for this version and split"
        )

    def read_image(name: str) -> bytes:
        if (
            not name.startswith(("raw-source-data/", "processed-source-data/"))
            or "\\" in name
            or any(part in ("", ".", "..") for part in name.split("/"))
        ):
            raise ValueError(f"Invalid COCO file_name: {name}")
        version_id = None
        if manifest["status"] == "published":
            artifact = manifest.get("artifacts", {}).get(name, {})
            if manifest.get("media_pin") == "sha256":
                data = read(name, None)
                if sha256(data).hexdigest() != artifact.get("sha256"):
                    raise ValueError(f"Published media checksum mismatch: {name}")
                return data
            version_id = artifact.get("version_id")
            if not isinstance(version_id, str) or not version_id.strip():
                raise ValueError(f"Missing published blob version for {name}")
        return read(name, version_id)

    return read_image


def reviewed_split(payload: bytes, manifest: dict, split: str) -> tuple[dict, int]:
    path = f"annotations/instances_{split}.json"
    expected = manifest.get("artifacts", {}).get(path, {}).get("sha256")
    verified = expected == sha256(payload).hexdigest()
    if (
        manifest["status"] == "published"
        and manifest.get("media_pin") == "sha256"
        and not verified
    ):
        raise ValueError("Published annotation checksum mismatch")
    data = json.loads(payload)
    images = data["images"]
    if len({image["id"] for image in images}) != len(images):
        raise ValueError("Duplicate COCO IDs in images")
    spec = manifest["splits"][split]
    imported = (
        verified
        and not any("label_status" in image for image in images)
        and spec.get("boxes", 0) > 0
        and spec.get("images") == len(images)
        and spec.get("negative_images")
        == len(images) - len({a["image_id"] for a in data["annotations"]})
    )
    reviewed = [
        image for image in images if imported or image.get("label_status") == "reviewed"
    ]
    if not reviewed:
        raise ValueError("No reviewed images in this split")
    if len(reviewed) == len(images):
        return data, len(images)
    if manifest["status"] == "published":
        raise ValueError("Published splits must be fully reviewed")
    excluded = {
        image["id"] for image in images if image.get("label_status") != "reviewed"
    }
    return {
        **data,
        "images": reviewed,
        "annotations": [
            a for a in data["annotations"] if a["image_id"] not in excluded
        ],
    }, len(images)


def index_coco_detection_dataset(
    coco_data: dict[str, Any],
) -> tuple[
    dict[int, CocoImage], dict[int, list[tuple[float, float, float, float]]], int
]:
    raw_images = coco_data.get("images", [])
    raw_categories = coco_data.get("categories", [])
    raw_annotations = coco_data.get("annotations", [])

    images: dict[int, CocoImage] = {}
    for entry in raw_images:
        image_id = int(entry["id"])
        if image_id in images:
            raise ValueError("Duplicate COCO IDs in images")
        images[image_id] = CocoImage(
            image_id=image_id,
            file_name=str(entry["file_name"]),
            width=int(entry["width"]),
            height=int(entry["height"]),
        )

    categories: dict[int, str] = {}
    for entry in raw_categories:
        cat_id = int(entry["id"])
        if cat_id in categories:
            raise ValueError("Duplicate COCO IDs in categories")
        categories[cat_id] = str(entry["name"])

    if not images:
        raise ValueError("Empty COCO split")
    if len(categories) != 1:
        raise ValueError("Expected exactly one COCO category for rain-drop detection")

    category_id = next(iter(categories))
    seen_ann_ids: set[int] = set()
    boxes_by_image: dict[int, list[tuple[float, float, float, float]]] = {}
    for ann in raw_annotations:
        ann_id = int(ann["id"])
        if ann_id in seen_ann_ids:
            raise ValueError("Duplicate COCO IDs in annotations")
        seen_ann_ids.add(ann_id)

        image_id = int(ann["image_id"])
        ann_category_id = int(ann["category_id"])
        if image_id not in images or ann_category_id not in categories:
            raise ValueError("Invalid COCO annotation links")
        if ann.get("ignore"):
            continue
        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"Expected 4-element bbox for annotation {ann_id}")
        x, y, width, height = (float(v) for v in bbox)
        if width <= 0.0 or height <= 0.0:
            continue
        boxes_by_image.setdefault(image_id, []).append((x, y, width, height))

    return images, boxes_by_image, category_id
