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



class MonitorAlertSummaryAgent(AgentBase):
    """
    Base agent for monitor alert summary (Stage 1, Step 1)
    Each monitor type has a dedicated agent instance
    """

    def __init__(self, config: SystemConfig, monitor_type: MonitorType):
        super().__init__(config)
        self.monitor_type = monitor_type
        self.llm = ChatOpenAI(
            model=config.summary_model,
            temperature=config.summary_temperature
        )
        self.name = "MonitorAlertSummaryAgent"
        self.config = config
        self.parser = PydanticOutputParser(pydantic_object=AlertSummaryOutput)
        
    def get_system_prompt(self) -> str:
        with open(self.config.prompt_file, 'r') as f:
            prompts = f.read()
            prompts = yaml.safe_load(prompts)
        return prompts['monitor_alert_agent']['description']

    def get_few_shot_examples(self) -> List[Dict[str, str]]:
        """Monitor-type specific examples"""
        examples = {
            MonitorType.DEVICE_PING_LOG: [
                {
                    "input": "Device: R1-VM-01, Timestamp: 2024-01-20 16:03:11, Dropped Ping Count: 45/50, Target: GATE-VM-4",
                    "output": "Device R1-VM-01 experienced severe ping drops (45 out of 50 packets) to GATE-VM-4 starting at 16:03:11. This indicates potential network connectivity issues or device failure."
                }
            ],
            MonitorType.PORT_DOWN_EVENTS: [
                {
                    "input": "Device: GATE-VM-4, Port: HU1/12, Status: Down, Timestamp: 2024-01-20 16:05:00, Duration: 120s",
                    "output": "Port HU1/12 on GATE-VM-4 went down at 16:05:00 and remained down for 120 seconds. This suggests port-level failure or link flapping."
                }
            ]
        }
        return examples.get(self.monitor_type, [])
    
    async def execute(self, device_name: str, alerts: List[MonitorAlert]) -> AlertSummary:
        """Summarize alerts for a specific device and monitor type"""
        
        if not alerts:
            return AlertSummary(
                device_name=device_name,
                monitor_type=self.monitor_type,
                digest="No alerts detected",
                key_information={}
            )
        
        # Format alerts for prompt
        alerts_text = "\n".join([
            f"- Time: {alert.timestamp}, Level: {alert.level}, Brief: {alert.brief}"
            for alert in alerts
        ])
        
        prompt = ChatPromptTemplate.from_template(self.get_system_prompt())
        chain = prompt | self.llm | self.parser
        
        try:
            result = await chain.ainvoke({
                "monitor_type": self.monitor_type.value,
                "alerts": alerts_text,
                "format_instructions": self.parser.get_format_instructions()
            })
            return result.summary
        except Exception as e:
            # Fallback summary
            return AlertSummary(
                device_name=device_name,
                monitor_type=self.monitor_type,
                digest=f"Error processing alerts: {str(e)}",
                key_information={"error": str(e), "alert_count": len(alerts)}
            )