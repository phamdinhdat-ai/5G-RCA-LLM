from typing import List, Dict, Tuple
import numpy as np
from scipy.special import softmax
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
import asyncio

import yaml


from vrca.configs.base import SystemConfig, MonitorType, AnomalyType
from vrca.models.structed import MonitorAlert, AlertSummary,  DeviceAnalysisReport, DeviceAnomalyAnalysis, TopologyRelation, TimelineEvent
from vrca.models.outputs import JointScoringOutput, AnomalyAnalysisOutput, AlertSummaryOutput
from vrca.agents.base import AgentBase



class JointScoringAgent(AgentBase):

    def __init__(self, config: SystemConfig):
        super().__init__(config)
        self.llm = ChatOpenAI(
            model=config.reasoning_model,
            temperature=config.reasoning_temperature
        )
        self.name = "JointScoringAgent"
        self.config = config
        self.parser = PydanticOutputParser(pydantic_object=JointScoringOutput)
    
    def get_system_prompt(self) -> str:
        with open(self.config.prompt_file, 'r') as f:
            prompts = f.read()
            prompts = yaml.safe_load(prompts)
        return prompts['joint_scoring_agent']['description']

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