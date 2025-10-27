"""
BiAn Network Failure Localization System
Part 3: Joint Scoring and Integrated Reasoning Agents

Implements Stage 1 Step 3 and Stage 2 reasoning
"""

from typing import List, Dict, Tuple
import numpy as np
from scipy.special import softmax
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
import asyncio

# Import from previous parts
from bian_part1 import (
    AgentBase, BiAnConfig, DeviceAnalysisReport, TopologyRelation,
    TimelineEvent, AnomalyType, JointScoringOutput, IntegratedReasoningOutput
)


# ==================== Joint Scoring Agent (Stage 1, Step 3) ====================

class JointScoringAgent(AgentBase):
    """
    Joint scoring agent that consolidates single-device anomaly analyses
    to generate initial failure scores (Stage 1, Step 3)
    """
    
    def __init__(self, config: BiAnConfig):
        super().__init__(config)
        self.llm = ChatOpenAI(
            model=config.reasoning_model,
            temperature=config.reasoning_temperature
        )
        self.parser = PydanticOutputParser(pydantic_object=JointScoringOutput)
    
    def get_system_prompt(self) -> str:
        return """You are an experienced network operations engineer specializing in root cause analysis for complex network incidents.

Your task is to analyze anomaly reports from multiple suspect devices and generate failure scores indicating the likelihood that each device is the ERROR DEVICE (root cause).

**Key Principle from Operations Experience:**
The error device typically exhibits:
1. MORE SEVERE anomalies (e.g., DEVICE_DOWN > TRAFFIC_DROP > FLAPPING)
2. MORE NUMEROUS anomalies compared to affected neighbors
3. Anomalies that appear EARLIER in the timeline

**Anomaly Severity Ranking (highest to lowest):**
{severity_ranking}

**Device Anomaly Reports:**
{device_reports}

**Instructions:**
1. Compare the severity and quantity of anomalies across all devices
2. The device with the most severe and numerous anomalies is most suspicious
3. Devices with only partial or less severe symptoms are likely affected by the error device
4. Generate failure scores that sum to 1.0, with higher scores for more suspicious devices
5. Provide clear reasoning comparing the devices

**Response Format:**
{format_instructions}
"""
    
    def get_few_shot_examples(self) -> List[Dict[str, str]]:
        return [
            {
                "scenario": "Device A has DEVICE_DOWN + TRAFFIC_DROP, Device B has only FLAPPING",
                "reasoning": "Device A is the error device as it shows more severe anomalies"
            }
        ]
    
    def _format_device_reports(self, reports: Dict[str, DeviceAnalysisReport]) -> str:
        """Format device reports for prompt"""
        formatted = []
        for device_name, report in reports.items():
            anomalies = [
                f"  - {a.anomaly_type.value}: {'DETECTED' if a.detected else 'NOT DETECTED'} "
                f"(confidence: {a.confidence:.2f})"
                for a in report.anomalies if a.detected
            ]
            anomaly_text = "\n".join(anomalies) if anomalies else "  - No anomalies detected"
            
            formatted.append(f"""
**Device: {device_name}**
Anomaly Count: {report.anomaly_count}
Detected Anomalies:
{anomaly_text}
""")
        return "\n".join(formatted)
    
    def _get_severity_ranking(self) -> str:
        """Get anomaly severity ranking text"""
        sorted_anomalies = sorted(
            self.config.anomaly_severity.items(),
            key=lambda x: x[1],
            reverse=True
        )
        return "\n".join([
            f"{i+1}. {anomaly.value} (severity: {score:.1f})"
            for i, (anomaly, score) in enumerate(sorted_anomalies)
        ])
    
    async def execute(
        self, 
        device_reports: Dict[str, DeviceAnalysisReport]
    ) -> Dict[str, float]:
        """Generate failure scores for all devices"""
        
        if not device_reports:
            return {}
        
        # Single device case
        if len(device_reports) == 1:
            device_name = list(device_reports.keys())[0]
            return {device_name: 1.0}
        
        prompt = ChatPromptTemplate.from_template(self.get_system_prompt())
        chain = prompt | self.llm | self.parser
        
        try:
            result = await chain.ainvoke({
                "severity_ranking": self._get_severity_ranking(),
                "device_reports": self._format_device_reports(device_reports),
                "format_instructions": self.parser.get_format_instructions()
            })
            
            # Normalize scores to sum to 1.0
            scores = result.device_scores
            total = sum(scores.values())
            if total > 0:
                scores = {k: v/total for k, v in scores.items()}
            
            return scores
            
        except Exception as e:
            # Fallback: score based on anomaly count and severity
            return self._fallback_scoring(device_reports)
    
    def _fallback_scoring(self, reports: Dict[str, DeviceAnalysisReport]) -> Dict[str, float]:
        """Fallback scoring based on anomaly severity and count"""
        scores = {}
        for device_name, report in reports.items():
            score = 0.0
            for anomaly in report.anomalies:
                if anomaly.detected:
                    severity = self.config.anomaly_severity.get(anomaly.anomaly_type, 0.5)
                    score += severity * anomaly.confidence
            scores[device_name] = score
        
        # Normalize
        total = sum(scores.values())
        if total > 0:
            scores = {k: v/total for k, v in scores.items()}
        return scores


# ==================== Integrated Reasoning Agent (Stage 2) ====================

class IntegratedReasoningAgent(AgentBase):
    """
    Integrated reasoning agent combining all three pipelines:
    1. Device anomaly analysis
    2. Network topology
    3. Event timeline
    
    Implements Stage 2 reasoning with Rank of Ranks
    """
    
    def __init__(self, config: BiAnConfig):
        super().__init__(config)
        self.llm = ChatOpenAI(
            model=config.reasoning_model,
            temperature=config.reasoning_temperature
        )
        self.parser = PydanticOutputParser(pydantic_object=IntegratedReasoningOutput)
    
    def get_system_prompt(self) -> str:
        return """You are an experienced network operations engineer specializing in investigating complex incidents in large-scale networks.

Your task is to identify the ERROR DEVICE by analyzing:
1. Device anomaly reports (severity and count)
2. Network topology relationships (parent-child, propagation patterns)
3. Event timeline (which device showed anomalies first)

**Principles for Investigation (SOPs):**

1. **Anomaly Analysis**: Devices with more severe and numerous anomalies are more suspicious
2. **Topology Consideration**: 
   - Parent nodes can cause anomalies in child nodes
   - If Device A is parent of Device B, and both show anomalies, A is likely the root cause
   - Anomalies propagate downstream through network topology
3. **Timeline Priority**:
   - Devices with earlier anomalies are more suspicious
   - The error device typically shows symptoms before affected neighbors
4. **Alarm Count**: More alarms generally indicate higher suspicion

**Device Anomaly Analysis Reports:**
{anomaly_reports}

**Network Topology:**
{topology}

**Global Timeline:**
{timeline}

**Instructions:**
1. Analyze each device's anomalies and their severity
2. Consider topological relationships - parent devices are more suspicious
3. Check timeline - earlier anomalies indicate higher suspicion
4. Generate failure scores (sum to 1.0) with detailed explanation
5. Provide topology and timeline insights separately

**Response Format:**
{format_instructions}
"""
    
    def get_few_shot_examples(self) -> List[Dict[str, str]]:
        return [
            {
                "scenario": "Device A (parent) and Device B (child) both show anomalies, A showed symptoms first",
                "reasoning": "Device A is the error device due to parent-child relationship and earlier timeline"
            }
        ]
    
    def _format_anomaly_reports(self, reports: Dict[str, DeviceAnalysisReport]) -> str:
        """Format anomaly reports for prompt"""
        formatted = []
        for device_name, report in reports.items():
            detected = [a for a in report.anomalies if a.detected]
            if detected:
                anomalies_text = "\n".join([
                    f"    - {a.anomaly_type.value}: {a.conclusion}"
                    for a in detected
                ])
            else:
                anomalies_text = "    - No significant anomalies"
            
            formatted.append(f"""
<Device: {device_name}>
  Anomaly Count: {report.anomaly_count}
  Severity Score: {report.severity_score:.2f}
  Detected Anomalies:
{anomalies_text}
</Device>""")
        return "\n".join(formatted)
    
    def _format_topology(self, topology: List[TopologyRelation]) -> str:
        """Format topology relationships"""
        if not topology:
            return "No topology information available"
        
        formatted = []
        for rel in topology:
            formatted.append(
                f"[{rel.source_device}] --{rel.relationship_type}--> [{rel.target_device}] "
                f"(hops: {rel.hop_count})"
            )
        return "\n".join(formatted)
    
    def _format_timeline(self, events: List[TimelineEvent]) -> str:
        """Format timeline events"""
        if not events:
            return "No timeline information available"
        
        # Sort by timestamp
        sorted_events = sorted(events, key=lambda e: e.timestamp)
        
        formatted = []
        for event in sorted_events:
            formatted.append(
                f"{event.timestamp.strftime('%H:%M:%S')} - "
                f"[{event.device_name}] {event.event_type}: {event.description}"
            )
        return "\n".join(formatted)
    
    async def execute(
        self,
        device_reports: Dict[str, DeviceAnalysisReport],
        topology: List[TopologyRelation],
        timeline: List[TimelineEvent]
    ) -> Dict[str, float]:
        """
        Execute integrated reasoning with all three pipelines
        Returns failure scores for each device
        """
        
        if not device_reports:
            return {}
        
        if len(device_reports) == 1:
            device_name = list(device_reports.keys())[0]
            return {device_name: 1.0}
        
        prompt = ChatPromptTemplate.from_template(self.get_system_prompt())
        chain = prompt | self.llm | self.parser
        
        try:
            result = await chain.ainvoke({
                "anomaly_reports": self._format_anomaly_reports(device_reports),
                "topology": self._format_topology(topology),
                "timeline": self._format_timeline(timeline),
                "format_instructions": self.parser.get_format_instructions()
            })
            
            # Normalize scores
            scores = result.device_scores
            total = sum(scores.values())
            if total > 0:
                scores = {k: v/total for k, v in scores.items()}
            
            return scores
            
        except Exception as e:
            # Fallback to simpler scoring
            return self._fallback_scoring(device_reports, topology, timeline)
    
    def _fallback_scoring(
        self,
        reports: Dict[str, DeviceAnalysisReport],
        topology: List[TopologyRelation],
        timeline: List[TimelineEvent]
    ) -> Dict[str, float]:
        """Enhanced fallback scoring considering topology and timeline"""
        
        scores = {}
        
        for device_name, report in reports.items():
            # Base score from anomalies
            base_score = report.severity_score * report.anomaly_count
            
            # Topology boost: parent nodes get higher scores
            topology_boost = 1.0
            for rel in topology:
                if rel.source_device == device_name and rel.relationship_type == "parent":
                    topology_boost += 0.3
            
            # Timeline boost: earlier events get higher scores
            timeline_boost = 1.0
            device_events = [e for e in timeline if e.device_name == device_name]
            if device_events and timeline:
                earliest_device_time = min(e.timestamp for e in device_events)
                earliest_global_time = min(e.timestamp for e in timeline)
                if earliest_device_time == earliest_global_time:
                    timeline_boost += 0.5
            
            scores[device_name] = base_score * topology_boost * timeline_boost
        
        # Normalize
        total = sum(scores.values())
        if total > 0:
            scores = {k: v/total for k, v in scores.items()}
        
        return scores


# ==================== Rank of Ranks Calculator ====================

class RankOfRanksCalculator:
    """
    Implements Rank of Ranks mechanism to reduce LLM output randomness
    As described in Section 4.2 of the paper
    """
    
    @staticmethod
    def calculate(
        multiple_scores: Dict[str, List[float]]
    ) -> Tuple[Dict[str, float], Dict[str, int]]:
        """
        Calculate Rank of Ranks from multiple scoring runs
        
        Args:
            multiple_scores: {device_name: [score_run1, score_run2, ...]}
        
        Returns:
            average_ranks: {device_name: average_rank}
            final_ranking: {device_name: final_rank_position}
        """
        
        devices = list(multiple_scores.keys())
        num_runs = len(next(iter(multiple_scores.values())))
        
        # Step 1: Get ranks for each run
        ranks_per_run = []
        for run_idx in range(num_runs):
            run_scores = {
                device: scores[run_idx] 
                for device, scores in multiple_scores.items()
            }
            # Rank devices (1 = highest score)
            sorted_devices = sorted(
                run_scores.items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            run_ranks = {
                device: rank + 1 
                for rank, (device, _) in enumerate(sorted_devices)
            }
            ranks_per_run.append(run_ranks)
        
        # Step 2: Calculate average rank for each device
        average_ranks = {}
        for device in devices:
            ranks = [run_ranks[device] for run_ranks in ranks_per_run]
            average_ranks[device] = np.mean(ranks)
        
        # Step 3: Final ranking based on average ranks (lower is better)
        sorted_by_avg_rank = sorted(
            average_ranks.items(),
            key=lambda x: x[1]
        )
        final_ranking = {
            device: rank + 1
            for rank, (device, _) in enumerate(sorted_by_avg_rank)
        }
        
        return average_ranks, final_ranking


# ==================== Utility Functions ====================

def calculate_entropy(scores: Dict[str, float]) -> float:
    """
    Calculate Shannon entropy of failure scores
    Used for early stopping decision
    
    Lower entropy = higher confidence (more concentrated scores)
    Higher entropy = lower confidence (more uniform scores)
    """
    if not scores:
        return 0.0
    
    score_array = np.array(list(scores.values()))
    # Apply softmax to ensure valid probability distribution
    probabilities = softmax(score_array)
    
    # Calculate entropy
    entropy = -np.sum(probabilities * np.log(probabilities + 1e-10))
    
    # Normalize by max entropy (uniform distribution)
    max_entropy = np.log(len(scores))
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
    
    return normalized_entropy


def apply_top_p_filter(
    scores: Dict[str, float],
    p_threshold: float = 0.9
) -> List[str]:
    """
    Apply Top-p filtering to retain most suspicious devices
    As described in Section 4.2
    
    Args:
        scores: Device failure scores
        p_threshold: Cumulative probability threshold
    
    Returns:
        List of device names to retain
    """
    if not scores:
        return []
    
    # Sort by score descending
    sorted_devices = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )
    
    # Apply softmax for probability distribution
    score_array = np.array([s for _, s in sorted_devices])
    probabilities = softmax(score_array)
    
    # Accumulate until threshold
    cumulative = 0.0
    retained_devices = []
    
    for (device, _), prob in zip(sorted_devices, probabilities):
        cumulative += prob
        retained_devices.append(device)
        if cumulative >= p_threshold:
            break
    
    # Ensure at least 2 devices for comparison
    if len(retained_devices) < 2 and len(sorted_devices) >= 2:
        retained_devices = [d for d, _ in sorted_devices[:2]]
    
    return retained_devices


print("✓ BiAn Part 3: Scoring and reasoning agents loaded successfully")