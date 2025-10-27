"""
BiAn Network Failure Localization System
Part 4: LangGraph Workflow Implementation

Implements the complete two-stage reasoning workflow using LangGraph
"""

from typing import TypedDict, List, Dict, Optional, Annotated
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import asyncio
import time
from datetime import datetime

# Import from previous parts
from bian_part1 import (
    BiAnConfig, MonitorAlert, DeviceAnalysisReport, 
    AlertSummary, DeviceAnomalyAnalysis, AnomalyType,
    FailureLocalizationResult, DeviceScore, TopologyRelation,
    TimelineEvent, Stage1State, Stage2State
)
from bian_part2 import Stage1Coordinator
from bian_part3 import (
    JointScoringAgent, IntegratedReasoningAgent, 
    RankOfRanksCalculator, calculate_entropy, apply_top_p_filter
)


# ==================== LangGraph State Definition ====================

class BiAnWorkflowState(TypedDict):
    """Complete state for BiAn workflow in LangGraph"""
    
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


# ==================== LangGraph Nodes ====================

class BiAnWorkflow:
    """Main BiAn workflow orchestrator using LangGraph"""
    
    def __init__(self, config: BiAnConfig):
        self.config = config
        self.stage1_coordinator = Stage1Coordinator(config)
        self.joint_scoring_agent = JointScoringAgent(config)
        self.integrated_reasoning_agent = IntegratedReasoningAgent(config)
        self.rank_calculator = RankOfRanksCalculator()
        
        # Build LangGraph workflow
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow"""
        
        # Create graph
        workflow = StateGraph(BiAnWorkflowState)
        
        # Add nodes
        workflow.add_node("initialize", self._initialize_node)
        workflow.add_node("stage1_step1_summarize", self._stage1_step1_node)
        workflow.add_node("stage1_step2_analyze", self._stage1_step2_node)
        workflow.add_node("stage1_step3_score", self._stage1_step3_node)
        workflow.add_node("check_early_stop", self._check_early_stop_node)
        workflow.add_node("stage2_prepare", self._stage2_prepare_node)
        workflow.add_node("stage2_reasoning", self._stage2_reasoning_node)
        workflow.add_node("finalize", self._finalize_node)
        
        # Define edges
        workflow.set_entry_point("initialize")
        workflow.add_edge("initialize", "stage1_step1_summarize")
        workflow.add_edge("stage1_step1_summarize", "stage1_step2_analyze")
        workflow.add_edge("stage1_step2_analyze", "stage1_step3_score")
        workflow.add_edge("stage1_step3_score", "check_early_stop")
        
        # Conditional edge: early stop or continue to stage 2
        workflow.add_conditional_edges(
            "check_early_stop",
            self._should_continue_to_stage2,
            {
                "continue": "stage2_prepare",
                "stop": "finalize"
            }
        )
        
        workflow.add_edge("stage2_prepare", "stage2_reasoning")
        workflow.add_edge("stage2_reasoning", "finalize")
        workflow.add_edge("finalize", END)
        
        return workflow.compile(checkpointer=MemorySaver())
    
    # ==================== Node Implementations ====================
    
    async def _initialize_node(self, state: BiAnWorkflowState) -> BiAnWorkflowState:
        """Initialize the workflow"""
        state["processing_start_time"] = time.time()
        state["errors"] = []
        state["stage_completed"] = 0
        state["should_continue_to_stage2"] = False
        state["alert_summaries"] = {}
        state["device_analyses"] = {}
        state["stage1_scores"] = {}
        state["stage2_score_runs"] = {}
        
        print(f"🚀 Initializing BiAn for incident: {state['incident_id']}")
        print(f"   Candidate devices: {state['candidate_devices']}")
        
        return state
    
    async def _stage1_step1_node(self, state: BiAnWorkflowState) -> BiAnWorkflowState:
        """Stage 1, Step 1: Monitor Alert Summary"""
        print("📊 Stage 1, Step 1: Summarizing monitor alerts...")
        
        try:
            # Process alerts for each device in parallel
            tasks = []
            for device_name in state["candidate_devices"]:
                device_alerts = state["monitor_alerts"].get(device_name, [])
                if device_alerts:
                    tasks.append(
                        self.stage1_coordinator.process_device_alerts(
                            device_name, device_alerts
                        )
                    )
            
            if tasks:
                results = await asyncio.gather(*tasks)
                
                # Store summaries
                for device_name, summaries in zip(state["candidate_devices"], results):
                    if summaries:
                        state["alert_summaries"][device_name] = summaries
            
            print(f"   ✓ Summarized alerts for {len(state['alert_summaries'])} devices")
            
        except Exception as e:
            error_msg = f"Stage 1 Step 1 error: {str(e)}"
            state["errors"].append(error_msg)
            print(f"   ✗ {error_msg}")
        
        return state
    
    async def _stage1_step2_node(self, state: BiAnWorkflowState) -> BiAnWorkflowState:
        """Stage 1, Step 2: Single-Device Anomaly Analysis"""
        print("🔍 Stage 1, Step 2: Analyzing device anomalies...")
        
        try:
            # Analyze each device in parallel
            tasks = []
            for device_name in state["candidate_devices"]:
                summaries = state["alert_summaries"].get(device_name, [])
                if summaries:
                    tasks.append(
                        self.stage1_coordinator.analyze_device_anomalies(
                            device_name, summaries
                        )
                    )
            
            if tasks:
                results = await asyncio.gather(*tasks)
                
                # Build device analysis reports
                for device_name, analyses in zip(state["candidate_devices"], results):
                    if analyses:
                        detected = [a for a in analyses if a.detected]
                        
                        # Calculate severity score
                        severity_score = 0.0
                        for anomaly in detected:
                            weight = self.config.anomaly_severity.get(
                                anomaly.anomaly_type, 0.5
                            )
                            severity_score += weight * anomaly.confidence
                        
                        if detected:
                            severity_score /= len(detected)
                        
                        report = DeviceAnalysisReport(
                            device_name=device_name,
                            anomalies=analyses,
                            alert_summaries=state["alert_summaries"].get(device_name, []),
                            anomaly_count=len(detected),
                            severity_score=severity_score
                        )
                        state["device_analyses"][device_name] = report
            
            print(f"   ✓ Analyzed {len(state['device_analyses'])} devices")
            
        except Exception as e:
            error_msg = f"Stage 1 Step 2 error: {str(e)}"
            state["errors"].append(error_msg)
            print(f"   ✗ {error_msg}")
        
        return state
    
    async def _stage1_step3_node(self, state: BiAnWorkflowState) -> BiAnWorkflowState:
        """Stage 1, Step 3: Joint Scoring"""
        print("🎯 Stage 1, Step 3: Generating initial failure scores...")
        
        try:
            if state["device_analyses"]:
                scores = await self.joint_scoring_agent.execute(
                    state["device_analyses"]
                )
                state["stage1_scores"] = scores
                
                # Calculate entropy for early stop decision
                state["entropy"] = calculate_entropy(scores)
                
                print(f"   ✓ Generated scores (entropy: {state['entropy']:.3f})")
                for device, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
                    print(f"      {device}: {score:.3f}")
            else:
                state["errors"].append("No device analyses available for scoring")
            
        except Exception as e:
            error_msg = f"Stage 1 Step 3 error: {str(e)}"
            state["errors"].append(error_msg)
            print(f"   ✗ {error_msg}")
        
        state["stage_completed"] = 1
        return state
    
    async def _check_early_stop_node(self, state: BiAnWorkflowState) -> BiAnWorkflowState:
        """Check if early stop criteria is met"""
        
        if not self.config.enable_early_stop:
            state["should_continue_to_stage2"] = True
            print("⚡ Early stop disabled, continuing to Stage 2")
            return state
        
        entropy = state.get("entropy", 1.0)
        threshold = self.config.entropy_threshold
        
        if entropy < threshold:
            # High confidence, stop early
            state["should_continue_to_stage2"] = False
            print(f"🛑 Early stop: entropy {entropy:.3f} < threshold {threshold:.3f}")
            print("   High confidence in Stage 1 results")
        else:
            # Low confidence, continue to Stage 2
            state["should_continue_to_stage2"] = True
            print(f"▶️  Continuing to Stage 2: entropy {entropy:.3f} >= threshold {threshold:.3f}")
        
        return state
    
    def _should_continue_to_stage2(self, state: BiAnWorkflowState) -> str:
        """Conditional edge function"""
        return "continue" if state["should_continue_to_stage2"] else "stop"
    
    async def _stage2_prepare_node(self, state: BiAnWorkflowState) -> BiAnWorkflowState:
        """Prepare for Stage 2: Apply Top-p filtering"""
        print("🔄 Stage 2 Preparation: Filtering devices with Top-p...")
        
        try:
            # Apply Top-p filter
            filtered_devices = apply_top_p_filter(
                state["stage1_scores"],
                self.config.top_p_threshold
            )
            state["stage2_devices"] = filtered_devices
            
            print(f"   ✓ Retained {len(filtered_devices)} devices for Stage 2:")
            print(f"      {', '.join(filtered_devices)}")
            
        except Exception as e:
            error_msg = f"Stage 2 preparation error: {str(e)}"
            state["errors"].append(error_msg)
            print(f"   ✗ {error_msg}")
            # Fallback: use all devices
            state["stage2_devices"] = list(state["stage1_scores"].keys())
        
        return state
    
    async def _stage2_reasoning_node(self, state: BiAnWorkflowState) -> BiAnWorkflowState:
        """Stage 2: Integrated Reasoning with Rank of Ranks"""
        print(f"🧠 Stage 2: Integrated reasoning ({self.config.num_reasoning_rounds} rounds)...")
        
        try:
            # Filter device reports for Stage 2
            filtered_reports = {
                device: state["device_analyses"][device]
                for device in state["stage2_devices"]
                if device in state["device_analyses"]
            }
            
            # Get topology and timeline data
            topology = state.get("topology_relations", [])
            timeline = state.get("timeline_events", [])
            
            # Filter topology to only include Stage 2 devices
            if topology:
                topology = [
                    rel for rel in topology
                    if rel.source_device in state["stage2_devices"]
                    or rel.target_device in state["stage2_devices"]
                ]
            
            # Filter timeline to only include Stage 2 devices
            if timeline:
                timeline = [
                    event for event in timeline
                    if event.device_name in state["stage2_devices"]
                ]
            
            # Run multiple reasoning rounds for Rank of Ranks
            tasks = [
                self.integrated_reasoning_agent.execute(
                    filtered_reports, topology, timeline
                )
                for _ in range(self.config.num_reasoning_rounds)
            ]
            
            score_results = await asyncio.gather(*tasks)
            
            # Organize scores by device
            stage2_scores = {}
            for device in state["stage2_devices"]:
                stage2_scores[device] = [
                    result.get(device, 0.0) for result in score_results
                ]
            
            state["stage2_score_runs"] = stage2_scores
            
            # Calculate Rank of Ranks
            avg_ranks, final_ranking = self.rank_calculator.calculate(stage2_scores)
            state["average_ranks"] = avg_ranks
            state["final_ranking"] = final_ranking
            
            print("   ✓ Stage 2 reasoning complete")
            print("   📊 Rank of Ranks results:")
            for device in sorted(final_ranking.keys(), key=lambda d: final_ranking[d]):
                rank = final_ranking[device]
                avg_rank = avg_ranks[device]
                scores = stage2_scores[device]
                print(f"      #{rank} {device}: avg_rank={avg_rank:.2f}, scores={[f'{s:.3f}' for s in scores]}")
            
            state["stage_completed"] = 2
            
        except Exception as e:
            error_msg = f"Stage 2 reasoning error: {str(e)}"
            state["errors"].append(error_msg)
            print(f"   ✗ {error_msg}")
        
        return state
    
    async def _finalize_node(self, state: BiAnWorkflowState) -> BiAnWorkflowState:
        """Finalize results and create output"""
        print("✅ Finalizing results...")
        
        try:
            processing_time = time.time() - state["processing_start_time"]
            
            # Determine which scores to use
            if state["stage_completed"] == 2:
                # Use Stage 2 results
                final_ranking = state["final_ranking"]
                avg_ranks = state["average_ranks"]
                
                # Convert to scores (inverse of rank)
                max_rank = max(final_ranking.values())
                final_scores = {
                    device: (max_rank + 1 - rank) / max_rank
                    for device, rank in final_ranking.items()
                }
                
                early_stopped = False
            else:
                # Use Stage 1 results
                final_scores = state["stage1_scores"]
                final_ranking = {
                    device: rank + 1
                    for rank, device in enumerate(
                        sorted(final_scores.keys(), key=lambda d: final_scores[d], reverse=True)
                    )
                }
                early_stopped = True
            
            # Create ranked device scores
            ranked_devices = []
            for device in sorted(final_ranking.keys(), key=lambda d: final_ranking[d]):
                report = state["device_analyses"].get(device)
                if report:
                    detected_anomalies = [
                        a.anomaly_type for a in report.anomalies if a.detected
                    ]
                    evidence = []
                    for a in report.anomalies:
                        if a.detected:
                            evidence.extend(a.evidence)
                    
                    explanation = f"Device {device} ranked #{final_ranking[device]}. "
                    if state["stage_completed"] == 2:
                        explanation += f"Average rank across {self.config.num_reasoning_rounds} runs: {avg_ranks[device]:.2f}. "
                    explanation += f"Detected {len(detected_anomalies)} anomalies with severity score {report.severity_score:.2f}."
                    
                    device_score = DeviceScore(
                        device_name=device,
                        failure_score=final_scores[device],
                        rank=final_ranking[device],
                        explanation=explanation,
                        supporting_evidence=evidence[:5],  # Top 5 evidence
                        anomalies_detected=detected_anomalies
                    )
                    ranked_devices.append(device_score)
            
            # Identify error device (rank 1)
            error_device = ranked_devices[0].device_name if ranked_devices else "Unknown"
            confidence = ranked_devices[0].failure_score if ranked_devices else 0.0
            
            # Create final result
            result = FailureLocalizationResult(
                incident_id=state["incident_id"],
                ranked_devices=ranked_devices,
                error_device=error_device,
                confidence=confidence,
                processing_time_seconds=processing_time,
                stage_completed=state["stage_completed"],
                early_stopped=early_stopped,
                metadata={
                    "entropy": state.get("entropy", 0.0),
                    "num_candidates": len(state["candidate_devices"]),
                    "errors": state["errors"]
                }
            )
            
            state["result"] = result
            
            print(f"\n{'='*60}")
            print(f"🎯 ERROR DEVICE IDENTIFIED: {error_device}")
            print(f"   Confidence: {confidence:.2%}")
            print(f"   Processing Time: {processing_time:.2f}s")
            print(f"   Stage Completed: {state['stage_completed']}")
            print(f"   Early Stopped: {early_stopped}")
            print(f"{'='*60}\n")
            
        except Exception as e:
            error_msg = f"Finalization error: {str(e)}"
            state["errors"].append(error_msg)
            print(f"   ✗ {error_msg}")
        
        return state
    
    # ==================== Main Execution ====================
    
    async def execute(
        self,
        incident_id: str,
        candidate_devices: List[str],
        monitor_alerts: Dict[str, List[MonitorAlert]],
        topology_relations: Optional[List[TopologyRelation]] = None,
        timeline_events: Optional[List[TimelineEvent]] = None
    ) -> FailureLocalizationResult:
        """
        Execute the complete BiAn workflow
        
        Args:
            incident_id: Unique identifier for the incident
            candidate_devices: List of suspect devices
            monitor_alerts: Monitoring alerts grouped by device
            topology_relations: Network topology relationships (optional)
            timeline_events: Timeline of events (optional)
        
        Returns:
            FailureLocalizationResult with ranked devices and explanations
        """
        
        # Initialize state
        initial_state: BiAnWorkflowState = {
            "incident_id": incident_id,
            "candidate_devices": candidate_devices,
            "monitor_alerts": monitor_alerts,
            "topology_relations": topology_relations or [],
            "timeline_events": timeline_events or [],
            "alert_summaries": {},
            "device_analyses": {},
            "stage1_scores": {},
            "entropy": 0.0,
            "should_continue_to_stage2": False,
            "stage2_devices": [],
            "stage2_score_runs": {},
            "average_ranks": {},
            "final_ranking": {},
            "result": None,
            "processing_start_time": 0.0,
            "stage_completed": 0,
            "errors": []
        }
        
        # Execute workflow
        final_state = await self.workflow.ainvoke(initial_state)
        
        return final_state["result"]


print("✓ BiAn Part 4: LangGraph workflow loaded successfully")