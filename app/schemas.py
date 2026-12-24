"""Request and response models."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TumourFeatures(BaseModel):
    """Measurements of one sample. Unknown fields are rejected."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "mean_radius": 17.99,
                "mean_texture": 10.38,
                "mean_smoothness": 0.1184,
                "mean_concavity": 0.3001,
                "mean_symmetry": 0.2419,
            }
        },
    )

    mean_radius: float = Field(gt=0, le=100)
    mean_texture: float = Field(gt=0, le=100)
    mean_smoothness: float = Field(gt=0, le=1)
    mean_concavity: float = Field(ge=0, le=1)
    mean_symmetry: float = Field(gt=0, le=1)


class Prediction(BaseModel):
    label: Literal["benign", "malignant"]
    malignant_probability: float = Field(ge=0, le=1)
    version: str


class Health(BaseModel):
    status: Literal["ok"]
    version: str
