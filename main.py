from pydantic import BaseModel
from sara_workflows.workflow import WorkflowArguments, run_workflow

from sara_rain_drop_detector.config.settings import settings
from sara_rain_drop_detector.main_rain_drop_detector import (
    run_rain_drop_detection_workflow,
)


class ExtrasModel(BaseModel):
    pass


def handle(arguments: WorkflowArguments[ExtrasModel]) -> dict[str, object]:
    return run_rain_drop_detection_workflow(arguments.input_locations[0])


if __name__ == "__main__":
    run_workflow(
        handle,
        description="Detect rain drops on a camera image",
        settings=settings,
        extras_model=ExtrasModel,
        single_image_analyzer="sara-rain-drop-detector",
    )
