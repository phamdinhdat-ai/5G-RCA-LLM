from typing import List, Dict
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
import asyncio

import yaml


from vrca.configs.base import SystemConfig, MonitorType, AnomalyType
from vrca.models.structed import MonitorAlert, AlertSummary,  DeviceAnalysisReport, DeviceAnomalyAnalysis, TopologyRelation, TimelineEvent
from vrca.models.outputs import JointScoringOutput, AnomalyAnalysisOutput, AlertSummaryOutput
from vrca.agents.base import AgentBase


class AnomalyAnalysisAgent(AgentBase):

    def __init__(self, config: SystemConfig, anomaly_type: AnomalyType):
        super().__init__(config)
        self.anomaly_type = anomaly_type
        self.llm = ChatOpenAI(
            model=config.analysis_model,
            temperature=config.analysis_temperature
        )
        self.name = "AnomalyAnalysisAgent"
        self.config = config
        self.parser = PydanticOutputParser(pydantic_object=AnomalyAnalysisOutput)
        
        # Map anomaly types to required monitor types (from Figure 5)
        self.required_monitors = self._get_required_monitors()
        
    def _get_required_monitors(self) -> List[MonitorType]:
        """Get required monitor types for this anomaly (from Figure 5)"""
        mapping = {
            AnomalyType.DEVICE_DOWN: [
                MonitorType.DEVICE_PING_LOG,
                MonitorType.DEVICE_DASHBOARD_ALARMS
            ],
            AnomalyType.CONGESTION: [
                MonitorType.LINK_TRAFFIC_USAGE,
                MonitorType.PACKET_ERROR
            ],
            AnomalyType.TRAFFIC_DROP: [
                MonitorType.TRAFFIC_DROP,
                MonitorType.LINK_STATES
            ],
            AnomalyType.FLAPPING: [
                MonitorType.DEVICE_DASHBOARD_ALARMS,
                MonitorType.PORT_DOWN_EVENTS
            ],
            AnomalyType.NETWORK_CHANGES: [
                MonitorType.COMMAND_HISTORY,
                MonitorType.DEVICE_CHANGE_HISTORY
            ],
            AnomalyType.SYSLOG_SURGE: [
                MonitorType.SYSLOG_VOLUME,
                MonitorType.HIGH_RISK_SYSLOG
            ],
            AnomalyType.ALARM_COUNT: [
                MonitorType.DEVICE_DASHBOARD_ALARMS
            ]
        }
        return mapping.get(self.anomaly_type, [])
    
    def get_system_prompt(self) -> str:
        with open(self.config.prompt_file, 'r') as f:
            prompts = f.read()
            prompts = yaml.safe_load(prompts)
        return prompts['anomaly_analysis_agent']['description']

    def _get_analysis_steps(self) -> str:
        """Get SOP analysis steps for this anomaly type"""
        steps = {
            AnomalyType.DEVICE_DOWN: """
                    Step 1: Check DEVICE_PING_LOG - Are there significant ping drops or total unreachability?
                    Step 2: Check DEVICE_DASHBOARD_ALARMS - Are there critical alarms about device status?
                    Step 3: Correlation - Do ping failures correlate with dashboard alarms temporally?
                    Step 4: Severity Assessment - Is the device completely down or experiencing partial failure?
                    """,
            AnomalyType.FLAPPING: """
                    Step 1: Check PORT_DOWN_EVENTS - Are there repeated port up/down events?
                    Step 2: Check DEVICE_DASHBOARD_ALARMS - Are there flapping-related alarms?
                    Step 3: Frequency Analysis - How many flap events occurred in what time window?
                    Step 4: Pattern Recognition - Is this continuous flapping or intermittent?
                    """,
            AnomalyType.TRAFFIC_DROP: """
                    Step 1: Check TRAFFIC_DROP monitor - Is there significant traffic volume reduction?
                    Step 2: Check LINK_STATES - Are links showing degraded state?
                    Step 3: Baseline Comparison - How does current traffic compare to normal baseline?
                    Step 4: Impact Assessment - What percentage of traffic is affected?
                    """,
            AnomalyType.CONGESTION: """
                    Step 1: Check LINK_TRAFFIC_USAGE - Are utilization levels above threshold (typically >80%)?
                    Step 2: Check PACKET_ERROR - Are there packet drops or errors due to buffer overflow?
                    Step 3: Duration Analysis - Is congestion sustained or sporadic?
                    Step 4: Bottleneck Identification - Which specific links or ports are congested?
                    """
                    }
        return steps.get(self.anomaly_type, "Analyze the available data systematically.")
    
    def get_few_shot_examples(self) -> List[Dict[str, str]]:
        return [
            {
                "scenario": f"{self.anomaly_type.value} detected",
                "reasoning": f"Multiple indicators point to {self.anomaly_type.value}"
            }
        ]
    
    async def execute(
        self, 
        device_name: str, 
        alert_summaries: List[AlertSummary]
    ) -> DeviceAnomalyAnalysis:
        """Analyze if device exhibits this anomaly type"""
        
        # Filter summaries to only required monitor types
        relevant_summaries = [
            s for s in alert_summaries 
            if s.monitor_type in self.required_monitors
        ]
        
        if not relevant_summaries:
            return DeviceAnomalyAnalysis(
                device_name=device_name,
                anomaly_type=self.anomaly_type,
                detected=False,
                confidence=1.0,
                reasoning_steps=["No relevant monitoring data available"],
                evidence=[],
                conclusion=f"No {self.anomaly_type.value} detected due to insufficient data"
            )
        
        # Format summaries
        summaries_text = "\n\n".join([
            f"**{s.monitor_type.value}**:\n{s.digest}"
            for s in relevant_summaries
        ])
        
        prompt = ChatPromptTemplate.from_template(self.get_system_prompt())
        chain = prompt | self.llm | self.parser
        
        try:
            result = await chain.ainvoke({
                "anomaly_type": self.anomaly_type.value,
                "analysis_steps": self._get_analysis_steps(),
                "summaries": summaries_text,
                "format_instructions": self.parser.get_format_instructions()
            })
            return result.analysis
        except Exception as e:
            return DeviceAnomalyAnalysis(
                device_name=device_name,
                anomaly_type=self.anomaly_type,
                detected=False,
                confidence=0.0,
                reasoning_steps=[f"Analysis error: {str(e)}"],
                evidence=[],
                conclusion=f"Unable to determine {self.anomaly_type.value} status"
            )