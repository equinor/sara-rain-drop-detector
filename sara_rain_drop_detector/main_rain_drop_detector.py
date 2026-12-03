import json
import logging
from pathlib import Path

from sara_workflows.blob_io import build_blob_service_client, download_blob_to_file
from sara_workflows.blob_storage_location import BlobStorageLocation

from sara_rain_drop_detector.config.settings import settings
from sara_rain_drop_detector.inference import detect_rain

logger = logging.getLogger(__name__)


def run_rain_drop_detection_workflow(
    input_location: BlobStorageLocation,
    result_output_file: str,
) -> None:
    """
    Runs the rain drop detection workflow.

    Args:
        input_location: The blob storage location of the image to analyze.
        result_output_file: The path to write the workflow result JSON to. The
            file is created after the workflow succeeds and contains
            'rain' (bool).
    """

    source_client = build_blob_service_client(
        settings.SOURCE_STORAGE_ACCOUNT, settings.SOURCE_STORAGE_CONNECTION_STRING
    )
    image_path = Path(input_location.blob_name)
    download_blob_to_file(source_client, input_location, image_path)
    logger.info(f"Saved image locally at {image_path}")

    rain_present = detect_rain(image_path)
    logger.info(f"Rain present: {rain_present}")

    result_path = Path(result_output_file)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps({"rain": rain_present}))
    logger.info(f"Wrote workflow result to {result_path}")
