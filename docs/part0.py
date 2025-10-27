"""
BiAn Network Failure Localization System
Part 1: Base Classes, Models, and Data Structures

Based on the SIGCOMM 2025 paper implementation
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime


# ==================== Enums ====================

class AnomalyType(str, Enum):
    """Device anomaly scenarios from the paper (Figure 5)"""
    DEVICE_DOWN = "device_down"
    CONGESTION = "congestion"
    TRAFFIC_DROP = "traffic_drop"
    FLAPPING = "flapping"
    NETWORK_CHANGES = "network_changes"
    SYSLOG_SURGE = "syslog_surge"
    ALARM_COUNT = "alarm_count"


class MonitorType(str, Enum):
    """Monitor alert types from the paper (Figure 5)"""
    TRAFFIC_DROP = "traffic_drop"
    DEVICE_DASHBOARD_ALARMS = "device_dashboard_alarms"
    LINK_STATES = "link_states"
    PACKET_ERROR = "packet_error"
    LINK_TRAFFIC_USAGE = "link_traffic_usage"
    PORT_DOWN_EVENTS = "port_down_events"
    HIGH_RISK_SYSLOG = "high_risk_syslog"
    DEVICE_PING_LOG = "device_ping_log"
    COMMAND_HISTORY = "command_history"
    DEVICE_CHANGE_HISTORY = "device_change_history"
    SYSLOG_VOLUME = "syslog_volume"


class RiskLevel(str, Enum):
    """Incident risk levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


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


# ==================== Agent State Models ====================

class Stage1State(BaseModel):
    """State for Stage 1 reasoning (Pipeline 1 only)"""
    incident_id: str
    candidate_devices: List[str]
    monitor_alerts: Dict[str, List[MonitorAlert]] = Field(default_factory=dict)
    alert_summaries: Dict[str, List[AlertSummary]] = Field(default_factory=dict)
    device_analyses: Dict[str, DeviceAnalysisReport] = Field(default_factory=dict)
    initial_scores: Dict[str, float] = Field(default_factory=dict)
    entropy: Optional[float] = None


class Stage2State(BaseModel):
    """State for Stage 2 reasoning (Pipelines 1, 2, 3 integrated)"""
    stage1_state: Stage1State
    topology_data: List[TopologyRelation] = Field(default_factory=list)
    timeline_events: List[TimelineEvent] = Field(default_factory=list)
    filtered_devices: List[str] = Field(default_factory=list)
    final_scores: Dict[str, List[float]] = Field(default_factory=dict)  # Multiple runs
    rank_of_ranks: Dict[str, float] = Field(default_factory=dict)


# ==================== Agent Output Models ====================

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


# ==================== Configuration ====================

class BiAnConfig(BaseModel):
    """Configuration for BiAn system"""
    # Model configurations
    summary_model: str = "gpt-4o-mini"  # Smaller model for summaries
    analysis_model: str = "gpt-4o-mini"  # Smaller model for analysis
    reasoning_model: str = "gpt-4o"  # Larger model for reasoning
    
    # Early stop configuration
    entropy_threshold: float = 0.75
    enable_early_stop: bool = True
    
    # Top-p filtering
    top_p_threshold: float = 0.9
    
    # Rank of Ranks configuration
    num_reasoning_rounds: int = 3
    
    # Parallel execution
    enable_parallel: bool = True
    max_workers: int = 10
    
    # Temperature settings
    summary_temperature: float = 0.1
    analysis_temperature: float = 0.2
    reasoning_temperature: float = 0.3
    
    # Anomaly severity weights (from operator experience)
    anomaly_severity: Dict[AnomalyType, float] = Field(default_factory=lambda: {
        AnomalyType.DEVICE_DOWN: 1.0,
        AnomalyType.TRAFFIC_DROP: 0.9,
        AnomalyType.FLAPPING: 0.8,
        AnomalyType.CONGESTION: 0.7,
        AnomalyType.NETWORK_CHANGES: 0.6,
        AnomalyType.SYSLOG_SURGE: 0.5,
        AnomalyType.ALARM_COUNT: 0.4,
    })


# ==================== Base Agent Class ====================

class AgentBase(ABC):
    """
    Abstract base class for all BiAn agents
    Following the paper's hierarchical reasoning design
    """
    
    def __init__(self, config: BiAnConfig):
        self.config = config
        self.llm = None  # Will be initialized by subclasses
        
    @abstractmethod
    def get_system_prompt(self) -> str:
        """Get the system prompt for this agent"""
        pass
    
    @abstractmethod
    def get_few_shot_examples(self) -> List[Dict[str, str]]:
        """Get few-shot examples for this agent"""
        pass
    
    @abstractmethod
    async def execute(self, *args, **kwargs) -> Any:
        """Execute the agent's task"""
        pass
    
    def format_prompt(self, **kwargs) -> str:
        """Format the prompt with given parameters"""
        return self.get_system_prompt().format(**kwargs)


print("✓ BiAn Part 1: Base classes and data models loaded successfully")