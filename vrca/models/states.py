from typing import List, Dict, Any, Optional, Tuple, TypedDict
from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime
from vrca.models.structed import MonitorAlert, AlertSummary, DeviceAnalysisReport, TopologyRelation, TimelineEvent, FailureLocalizationResult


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



class WorkflowState(TypedDict):
    
    # Input
    incident_id: str
    candidate_devices: List[str]
    monitor_alerts: Dict[str, List[MonitorAlert]]
    topology_relations: Optional[List[TopologyRelation]]
    timeline_events: Optional[List[TimelineEvent]]
    
    # Stage 1 outputs
    alert_summaries: Dict[str, List[AlertSummary]]
    device_analyses: Dict[str, DeviceAnalysisReport]
    stage1_scores: Dict[str, float]
    entropy: float
    
    # Early stop decision
    should_continue_to_stage2: bool
    
    # Stage 2 inputs (filtered)
    stage2_devices: List[str]
    
    # Stage 2 outputs (multiple runs for Rank of Ranks)
    stage2_score_runs: Dict[str, List[float]]
    average_ranks: Dict[str, float]
    final_ranking: Dict[str, int]
    
    # Final output
    result: Optional[FailureLocalizationResult]
    processing_start_time: float
    
    # Metadata
    stage_completed: int
    errors: List[str]
