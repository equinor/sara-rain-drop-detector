from pathlib import Path
from unittest.mock import patch

import pytest
from sara_workflows.blob_storage_location import BlobStorageLocation

from sara_rain_drop_detector import main_rain_drop_detector


@pytest.fixture
def input_location() -> BlobStorageLocation:
    return BlobStorageLocation(
        storage_account="src", blob_container="c", blob_name="img.png"
    )


def test_workflow_returns_true_when_rain_detected(
    input_location: BlobStorageLocation,
) -> None:
    with (
        patch.object(main_rain_drop_detector, "build_blob_service_client") as build,
        patch.object(main_rain_drop_detector, "download_blob_to_file") as download,
        patch.object(
            main_rain_drop_detector, "detect_rain", return_value=True
        ) as detect,
    ):
        result = main_rain_drop_detector.run_rain_drop_detection_workflow(
            input_location
        )

    download.assert_called_once_with(
        build.return_value, input_location, Path("img.png")
    )
    detect.assert_called_once_with(Path("img.png"))
    assert result == {"rain": True}


def test_workflow_returns_false_when_no_rain(
    input_location: BlobStorageLocation,
) -> None:
    with (
        patch.object(main_rain_drop_detector, "build_blob_service_client"),
        patch.object(main_rain_drop_detector, "download_blob_to_file"),
        patch.object(main_rain_drop_detector, "detect_rain", return_value=False),
    ):
        result = main_rain_drop_detector.run_rain_drop_detection_workflow(
            input_location
        )

    assert result == {"rain": False}
