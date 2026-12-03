from dotenv import load_dotenv
from pydantic import Field
from sara_workflows.settings import WorkflowSettings

load_dotenv()


class Settings(WorkflowSettings):
    OTEL_SERVICE_NAME: str = Field(default="sara-rain-drop-detector")
    MODEL_PATH: str = Field(default="/app/data/rain_detection_model.pt")
    DETECTION_CONFIDENCE_THRESHOLD: float = Field(default=0.25)


settings = Settings()
