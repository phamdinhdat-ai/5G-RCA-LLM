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
from vrca.agents.monitor_alert_agent import MonitorAlertSummaryAgent
from vrca.agents.anomaly_analysis_agent import AnomalyAnalysisAgent 






class Stage1Coordinator:
    """Coordinates parallel execution of Stage 1 agents"""
    
    def __init__(self, config: SystemConfig):
        self.config = config
        
        # Initialize all monitor summary agents
        self.summary_agents = {
            monitor_type: MonitorAlertSummaryAgent(config, monitor_type)
            for monitor_type in MonitorType
        }
        
        # Initialize all anomaly analysis agents
        self.analysis_agents = {
            anomaly_type: AnomalyAnalysisAgent(config, anomaly_type)
            for anomaly_type in AnomalyType
        }
    
    async def process_device_alerts(
        self, 
        device_name: str,
        alerts: List[MonitorAlert]
    ) -> List[AlertSummary]:
        """Process all monitor alerts for a device in parallel"""
        
        # Group alerts by monitor type
        alerts_by_type = {}
        for alert in alerts:
            if alert.monitor_type not in alerts_by_type:
                alerts_by_type[alert.monitor_type] = []
            alerts_by_type[alert.monitor_type].append(alert)
        
        # Process each monitor type in parallel
        tasks = [
            self.summary_agents[monitor_type].execute(device_name, device_alerts)
            for monitor_type, device_alerts in alerts_by_type.items()
        ]
        
        summaries = await asyncio.gather(*tasks)
        return summaries
    
    async def analyze_device_anomalies(
        self,
        device_name: str,
        alert_summaries: List[AlertSummary]
    ) -> List[DeviceAnomalyAnalysis]:
        """Analyze all anomaly types for a device in parallel"""
        
        tasks = [
            agent.execute(device_name, alert_summaries)
            for agent in self.analysis_agents.values()
        ]
        
        analyses = await asyncio.gather(*tasks)
        return analyses