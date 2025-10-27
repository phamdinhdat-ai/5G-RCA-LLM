from typing import List, Dict
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
import asyncio

import yaml


from vrca.configs.base import SystemConfig, MonitorType, AnomalyType
from vrca.models.structed import MonitorAlert, AlertSummary,  DeviceAnalysisReport, DeviceAnomalyAnalysis, TopologyRelation, TimelineEvent
from vrca.models.outputs import JointScoringOutput, AnomalyAnalysisOutput, AlertSummaryOutput, IntegratedReasoningOutput
from vrca.agents.base import AgentBase


class IntegratedReasoningAgent(AgentBase):
    
    def __init__(self, config: SystemConfig):
        super().__init__(config)
        self.llm = ChatOpenAI(
            model=config.reasoning_model,
            temperature=config.reasoning_temperature
        )
        self.name = "IntegratedReasoningAgent"
        self.config = config
        self.parser = PydanticOutputParser(pydantic_object=IntegratedReasoningOutput)
    
    def get_system_prompt(self) -> str:
        with open(self.config.prompt_file, 'r') as f:
            prompts = f.read()
            prompts = yaml.safe_load(prompts)
        return prompts['integrated_reason_agent']['description']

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