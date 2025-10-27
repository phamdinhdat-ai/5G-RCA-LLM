from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime

# ==================== Enums ====================

class AnomalyType(str, Enum):
    DEVICE_DOWN = "device_down"
    CONGESTION = "congestion"
    TRAFFIC_DROP = "traffic_drop"
    FLAPPING = "flapping"
    NETWORK_CHANGES = "network_changes"
    SYSLOG_SURGE = "syslog_surge"
    ALARM_COUNT = "alarm_count"


class MonitorType(str, Enum):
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
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class SystemConfig(BaseModel):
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
    
    
    prompt_file:str = "vrca/prompts/agents.yaml"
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
