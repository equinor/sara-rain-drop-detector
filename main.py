import logging

import typer
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from pydantic import Field
from sara_workflows.blob_storage_location import BlobStorageLocation
from sara_workflows.cli_inputs import parse_input_blob_storage_locations
from sara_workflows.logger import setup_logger
from sara_workflows.open_telemetry import setup_open_telemetry

from sara_rain_drop_detector.config.settings import settings
from sara_rain_drop_detector.main_rain_drop_detector import (
    run_rain_drop_detection_workflow,
)

setup_logger()
logger = logging.getLogger(__name__)
setup_open_telemetry(settings.OTEL_SERVICE_NAME, settings.OTEL_EXPORTER_OTLP_ENDPOINT)
tracer = trace.get_tracer(settings.OTEL_SERVICE_NAME)


class InputBlobStorageLocation(BlobStorageLocation):
    storage_account: str = Field(default="", alias="storageAccount")


app = typer.Typer()


@app.command()
def run_rain_drop_detection(
    input_blob_storage_locations: str = typer.Option(
        ...,
        help=(
            "JSON array of blob locations to analyze. sara-rain-drop-detector "
            "is a single-image analyzer, so the array must contain exactly "
            "one entry."
        ),
    ),
    output_blob_storage_location: str = typer.Option(
        "",
        help=(
            "All services in this family accept this option so they can be "
            "called the same way. This service does not use it."
            "JSON object describing the destination blob for the visualized image."
        ),
    ),
    extras: str = typer.Option(
        "",
        help=(
            "All services in this family accept this option so they can be "
            "called the same way. This service does not use it."
            "JSON object with extra per-workflow parameters."
        ),
    ),
    result_output_file: str = typer.Option(
        "/tmp/result.json",
        help=(
            "Local path to write the workflow result JSON to. The file is "
            "created after the workflow succeeds and contains 'rain' (bool)."
        ),
    ),
) -> None:
    # Every service in this family is called with the same set of arguments.
    # This one does not use these two, so we drop them here to make the
    # intent obvious and to silence unused-argument warnings.
    del output_blob_storage_location, extras

    image_location = parse_input_blob_storage_locations(
        input_blob_storage_locations,
        InputBlobStorageLocation,
        single_image_analyzer="sara-rain-drop-detector",
    )[0]

    with tracer.start_as_current_span(
        "cli.run",
        attributes={
            "src.container": image_location.blob_container,
            "src.blob": image_location.blob_name,
        },
    ) as span:
        try:
            run_rain_drop_detection_workflow(
                image_location,
                result_output_file,
            )
        except Exception as e:
            span.record_exception(e)
            span.set_status(Status(StatusCode.ERROR))
            raise


if __name__ == "__main__":
    app()
