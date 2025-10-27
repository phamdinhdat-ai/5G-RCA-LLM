from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime
from vrca.configs.bian import AnomalyType, MonitorType

# ==================== Data Models ====================

class MonitorAlert(BaseModel):
    """Raw monitor alert from monitoring system"""
    device_name: str
    monitor_type: MonitorType
    timestamp: datetime
    level: str
    brief: str
    event_source: Optional[str] = None
    fault_scenario: Optional[str] = None
    raw_data: Dict[str, Any] = Field(default_factory=dict)


class AlertSummary(BaseModel):
    """Condensed alert summary (Stage 1, Step 1 output)"""
    device_name: str
    monitor_type: MonitorType
    digest: str
    key_information: Dict[str, Any]
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None


class DeviceAnomalyAnalysis(BaseModel):
    """Single-device anomaly analysis (Stage 1, Step 2 output)"""
    device_name: str
    anomaly_type: AnomalyType
    detected: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning_steps: List[str]
    evidence: List[str]
    conclusion: str


class DeviceAnalysisReport(BaseModel):
    """Complete analysis report for a single device"""
    device_name: str
    anomalies: List[DeviceAnomalyAnalysis]
    alert_summaries: List[AlertSummary]
    anomaly_count: int
    severity_score: float = Field(ge=0.0, le=1.0)


class TopologyRelation(BaseModel):
    """Network topology relationship"""
    source_device: str
    target_device: str
    relationship_type: str  # "parent", "peer", "child"
    hop_count: int


class TimelineEvent(BaseModel):
    """Timeline event for temporal analysis"""
    timestamp: datetime
    device_name: str
    event_type: str
    description: str
    severity: int


class DeviceScore(BaseModel):
    """Device failure score with explanation"""
    device_name: str
    failure_score: float = Field(ge=0.0, le=1.0)
    rank: int
    explanation: str
    supporting_evidence: List[str]
    anomalies_detected: List[AnomalyType]


class FailureLocalizationResult(BaseModel):
    """Final output of BiAn system"""
    incident_id: str
    ranked_devices: List[DeviceScore]
    error_device: str
    confidence: float = Field(ge=0.0, le=1.0)
    processing_time_seconds: float
    stage_completed: int  # 1 or 2
    early_stopped: bool
    metadata: Dict[str, Any] = Field(default_factory=dict)
