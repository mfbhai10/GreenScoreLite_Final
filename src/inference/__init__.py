"""Inference entry points for GreenScoreLite pipelines."""

from .pipeline1_predict import predict as predict_pipeline1
from .pipeline2_predict import predict as predict_pipeline2

__all__ = ["predict_pipeline1", "predict_pipeline2"]
