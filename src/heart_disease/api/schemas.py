"""Request and response shapes of the API.

``PatientFeatures`` is written by hand, not generated from ``config.FEATURES``, so that it
stays readable and the Swagger page is clear. ``tests/test_api.py`` compares the two, so
they cannot drift apart unnoticed.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PatientFeatures(BaseModel):
    """One patient, in the original UCI codes. ``ca`` and ``thal`` may be null or omitted."""

    model_config = ConfigDict(
        extra="forbid",  # a misspelt field name is an error, not silently ignored
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "age": 57,
                "sex": 1,
                "cp": 4,
                "trestbps": 140,
                "chol": 241,
                "fbs": 0,
                "restecg": 0,
                "thalach": 123,
                "exang": 1,
                "oldpeak": 0.2,
                "slope": 2,
                "ca": 0,
                "thal": 7,
            }
        },
    )

    age: float = Field(ge=18, le=100, description="Age in years")
    sex: Literal[0, 1] = Field(description="0 = female, 1 = male")
    cp: Literal[1, 2, 3, 4] = Field(
        description="Chest pain: 1 = typical angina, 2 = atypical angina, "
        "3 = non-anginal, 4 = asymptomatic"
    )
    trestbps: float = Field(ge=70, le=250, description="Resting blood pressure (mm Hg)")
    chol: float = Field(ge=80, le=700, description="Serum cholesterol (mg/dl)")
    fbs: Literal[0, 1] = Field(description="Fasting blood sugar > 120 mg/dl: 0 = no, 1 = yes")
    restecg: Literal[0, 1, 2] = Field(
        description="Resting ECG: 0 = normal, 1 = ST-T abnormality, "
        "2 = left ventricular hypertrophy"
    )
    thalach: float = Field(ge=50, le=230, description="Maximum heart rate achieved (bpm)")
    exang: Literal[0, 1] = Field(description="Exercise-induced angina: 0 = no, 1 = yes")
    oldpeak: float = Field(ge=0, le=10, description="ST depression induced by exercise")
    slope: Literal[1, 2, 3] = Field(
        description="Slope of peak exercise ST segment: 1 = up, 2 = flat, 3 = down"
    )
    # Missing in some source rows, so the model pipeline can impute them.
    ca: int | None = Field(
        default=None, ge=0, le=3, description="Major vessels coloured by fluoroscopy (0-3)"
    )
    thal: Literal[3, 6, 7] | None = Field(
        default=None,
        description="Thallium scan: 3 = normal, 6 = fixed defect, 7 = reversible defect",
    )

    @field_validator("*", mode="before")
    @classmethod
    def reject_text_and_booleans(cls, value: Any) -> Any:
        """Pydantic would turn "57" into 57 and true into 1, which can hide a caller's mistake.
        predict.py rejects both as well. Whole floats such as 1.0 stay valid."""
        if isinstance(value, (str, bool)):
            raise ValueError("must be a number, not text or true/false")
        return value


class PredictionResponse(BaseModel):
    """The decision, the probability behind it and what is needed to trace it."""

    prediction: Literal[0, 1] = Field(description="1 when probability >= threshold")
    label: Literal["no_disease", "disease"]
    confidence: float = Field(ge=0, le=1, description="Probability of the predicted class")
    probability: float = Field(ge=0, le=1, description="Probability of disease")
    threshold: float = Field(description="Operating threshold chosen during training")
    model_version: str
    request_id: str = Field(description="Also in the X-Request-ID header and in the logs")
    warnings: list[str] = Field(description="Values outside the range seen in training")
