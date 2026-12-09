import logging
from pathlib import Path

from sara_workflows.blob_io import build_blob_service_client, download_blob_to_file
from sara_workflows.blob_storage_location import BlobStorageLocation

from sara_rain_drop_detector.config.settings import settings
from sara_rain_drop_detector.inference import detect_rain

logger = logging.getLogger(__name__)


def run_rain_drop_detection_workflow(
    input_location: BlobStorageLocation,
) -> dict[str, object]:
    """
    Runs the rain drop detection workflow.

    Args:
        input_location: The blob storage location of the image to analyze.

    Returns:
        The workflow result, containing 'rain' (bool).
    """

    source_client = build_blob_service_client(
        settings.SOURCE_STORAGE_ACCOUNT, settings.SOURCE_STORAGE_CONNECTION_STRING
    )
    image_path = Path(input_location.blob_name)
    download_blob_to_file(source_client, input_location, image_path)
    logger.info(f"Saved image locally at {image_path}")

    rain_present = detect_rain(image_path)
    logger.info(f"Rain present: {rain_present}")

    return {"rain": rain_present}
