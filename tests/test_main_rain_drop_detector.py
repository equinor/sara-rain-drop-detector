import json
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


def test_workflow_writes_true_when_rain_detected(
    tmp_path: Path, input_location: BlobStorageLocation
) -> None:
    result_file = tmp_path / "result.json"

    with (
        patch.object(main_rain_drop_detector, "build_blob_service_client") as build,
        patch.object(main_rain_drop_detector, "download_blob_to_file") as download,
        patch.object(
            main_rain_drop_detector, "detect_rain", return_value=True
        ) as detect,
    ):
        main_rain_drop_detector.run_rain_drop_detection_workflow(
            input_location, str(result_file)
        )

    download.assert_called_once_with(
        build.return_value, input_location, Path("img.png")
    )
    detect.assert_called_once_with(Path("img.png"))
    assert json.loads(result_file.read_text()) == {"rain": True}


def test_workflow_writes_false_when_no_rain(
    tmp_path: Path, input_location: BlobStorageLocation
) -> None:
    result_file = tmp_path / "result.json"

    with (
        patch.object(main_rain_drop_detector, "build_blob_service_client"),
        patch.object(main_rain_drop_detector, "download_blob_to_file"),
        patch.object(main_rain_drop_detector, "detect_rain", return_value=False),
    ):
        main_rain_drop_detector.run_rain_drop_detection_workflow(
            input_location, str(result_file)
        )

    assert json.loads(result_file.read_text()) == {"rain": False}
