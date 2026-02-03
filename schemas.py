"""Pydantic schemas — request & response bodies."""

from pydantic import BaseModel, Field


class PredictionInput(BaseModel):
    """Validated input for the /predict endpoint."""

    age: float = Field(..., ge=0, le=120, description="Patient age in years")
    bmi: float = Field(..., ge=10, le=60, description="Body Mass Index")
    glucose: float = Field(..., ge=0, le=300, description="Plasma glucose concentration")
    blood_pressure: float = Field(..., ge=0, le=200, description="Diastolic blood pressure (mm Hg)")

    # ── example for Swagger "Try it out" ──
    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 35,
                "bmi": 30.2,
                "glucose": 110,
                "blood_pressure": 78,
            }
        }
    }


class PredictionOutput(BaseModel):
    """Response returned by /predict."""

    diabetic: bool
    label: str                          # "Diabetic" | "Not Diabetic"
    input_received: PredictionInput     # echo back what was sent (useful for logging)
