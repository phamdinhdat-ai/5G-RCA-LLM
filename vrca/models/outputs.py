from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime
from vrca.models.structed import AlertSummary, DeviceAnomalyAnalysis

class AlertSummaryOutput(BaseModel):
    """Structured output for alert summary agent"""
    device_name: str
    summary: AlertSummary


class AnomalyAnalysisOutput(BaseModel):
    """Structured output for anomaly analysis agent"""
    device_name: str
    analysis: DeviceAnomalyAnalysis


class JointScoringOutput(BaseModel):
    """Structured output for joint scoring agent"""
    device_scores: Dict[str, float]
    reasoning: str
    anomaly_comparison: Dict[str, List[str]]


class IntegratedReasoningOutput(BaseModel):
    """Structured output for integrated reasoning agent"""
    device_scores: Dict[str, float]
    detailed_explanation: str
    topology_insights: List[str]
    timeline_insights: List[str]
    confidence_level: float