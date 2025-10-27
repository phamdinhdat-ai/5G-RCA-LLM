# BiAn: LLM-Based Network Failure Localization System

A production-ready implementation of the BiAn system from the SIGCOMM 2025 paper "Towards LLM-Based Failure Localization in Production-Scale Networks" by Alibaba Cloud.

## 🎯 Overview

BiAn is an intelligent network failure localization system that uses Large Language Models (LLMs) to assist network operators in identifying error devices during incidents. It processes massive volumes of monitoring data through hierarchical reasoning and multi-pipeline integration.

### Key Features

- **Hierarchical Reasoning**: Three-step process (Alert Summary → Anomaly Analysis → Joint Scoring)
- **Multi-Pipeline Integration**: Combines device anomalies, network topology, and event timeline
- **Two-Stage Architecture**: Stage 1 for initial scoring, Stage 2 for integrated reasoning
- **Early Stop Mechanism**: Saves compute resources for high-confidence cases
- **Rank of Ranks**: Reduces LLM randomness through multiple reasoning rounds
- **LangGraph Workflow**: Structured state management and execution flow

## 📊 System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     INPUT: Network Incident                      │
│  • Candidate Devices                                             │
│  • Monitor Alerts (11 types)                                     │
│  • Topology (optional)                                           │
│  • Timeline (optional)                                           │
└────────────────────────┬────────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────────┐
│                    STAGE 1: Pipeline 1 Only                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Step 1: Monitor Alert Summary (11 agents in parallel)          │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐       │
│  │ Ping Log │  │ Port Down│  │ Traffic  │  │   ...    │       │
│  │  Agent   │  │  Agent   │  │  Agent   │  │  Agent   │       │
│  └─────┬────┘  └─────┬────┘  └─────┬────┘  └─────┬────┘       │
│        └──────────────┴─────────────┴─────────────┘             │
│                         │                                        │
│  Step 2: Anomaly Analysis (7 agents in parallel)                │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐       │
│  │ Device   │  │Congestion│  │ Traffic  │  │   ...    │       │
│  │  Down    │  │ Analysis │  │  Drop    │  │ Analysis │       │
│  └─────┬────┘  └─────┬────┘  └─────┬────┘  └─────┬────┘       │
│        └──────────────┴─────────────┴─────────────┘             │
│                         │                                        │
│  Step 3: Joint Scoring Agent                                    │
│  ┌─────────────────────────────────────────────────┐            │
│  │ Compare anomalies across devices                │            │
│  │ Generate initial failure scores                 │            │
│  │ Calculate entropy for early stop                │            │
│  └───────────────────┬─────────────────────────────┘            │
│                      │                                           │
└──────────────────────┼───────────────────────────────────────────┘
                       │
              ┌────────▼─────────┐
              │ Check Early Stop │
              │ Entropy < 0.75?  │
              └────┬────────┬────┘
                   │        │
          YES (Stop)│        │NO (Continue)
                   │        │
┌──────────────────▼────────┼───────────────────────────────────────┐
│                            │         STAGE 2: Integrated          │
│                            │                                       │
│                  ┌─────────▼──────────┐                           │
│                  │   Top-p Filtering  │                           │
│                  │ Retain top devices │                           │
│                  └─────────┬──────────┘                           │
│                            │                                       │
│         ┌──────────────────┼──────────────────┐                  │
│         │                  │                  │                  │
│    ┌────▼────┐      ┌──────▼──────┐    ┌─────▼─────┐           │
│    │Pipeline1│      │  Pipeline2  │    │ Pipeline3 │           │
│    │ Anomaly │      │  Topology   │    │ Timeline  │           │
│    │ Reports │      │  Relations  │    │  Events   │           │
│    └────┬────┘      └──────┬──────┘    └─────┬─────┘           │
│         └──────────────────┼──────────────────┘                  │
│                            │                                       │
│         ┌──────────────────▼──────────────────┐                  │
│         │  Integrated Reasoning Agent (×3)    │                  │
│         │  • Run 3 times for Rank of Ranks    │                  │
│         │  • Consider all three pipelines     │                  │
│         └──────────────────┬──────────────────┘                  │
│                            │                                       │
│         ┌──────────────────▼──────────────────┐                  │
│         │    Rank of Ranks Calculator         │                  │
│         │  • Average ranks across 3 runs      │                  │
│         │  • Final device ranking             │                  │
│         └──────────────────┬──────────────────┘                  │
│                            │                                       │
└────────────────────────────┼───────────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────────┐
│                    OUTPUT: Localization Result                   │
│  • Ranked Devices with Scores                                    │
│  • Error Device (Top Rank)                                       │
│  • Confidence Score                                              │
│  • Detailed Explanations                                         │
│  • Supporting Evidence                                           │
└─────────────────────────────────────────────────────────────────┘
```

## 🏗️ Component Structure

### Part 1: Base Classes & Models (`bian_part1.py`)
- **Data Models**: MonitorAlert, AlertSummary, DeviceAnomalyAnalysis, etc.
- **Enums**: AnomalyType, MonitorType, RiskLevel
- **Configuration**: BiAnConfig with all system parameters
- **Base Classes**: AgentBase abstract class for all agents

### Part 2: Stage 1 Agents (`bian_part2.py`)
- **MonitorAlertSummaryAgent**: 11 specialized agents for different monitor types
- **AnomalyAnalysisAgent**: 7 agents for different anomaly scenarios
- **Stage1Coordinator**: Parallel execution orchestrator

### Part 3: Scoring & Reasoning (`bian_part3.py`)
- **JointScoringAgent**: Stage 1 Step 3 - initial scoring
- **IntegratedReasoningAgent**: Stage 2 - multi-pipeline reasoning
- **RankOfRanksCalculator**: Stability mechanism
- **Utility Functions**: Entropy calculation, Top-p filtering

### Part 4: LangGraph Workflow (`bian_part4.py`)
- **BiAnWorkflow**: Main orchestrator using LangGraph
- **State Management**: Complete workflow state tracking
- **Node Implementations**: All workflow steps
- **Conditional Routing**: Early stop decision logic

### Part 5: Tools & Examples (`bian_part5.py`)
- **TopologyExtractor**: Network topology simplification
- **TimelineGenerator**: Event timeline construction
- **TestDataGenerator**: Synthetic incident scenarios
- **Complete Examples**: End-to-end usage demonstrations

## 🚀 Quick Start

### Installation

```bash
pip install langchain langchain-openai langgraph pydantic numpy scipy
```

### Environment Setup

```bash
export OPENAI_API_KEY="your-api-key-here"
```

### Basic Usage

```python
import asyncio
from bian_part1 import BiAnConfig
from bian_part4 import BiAnWorkflow
from bian_part5 import TestDataGenerator, TopologyExtractor, TimelineGenerator

async def main():
    # 1. Configure BiAn
    config = BiAnConfig(
        entropy_threshold=0.75,
        num_reasoning_rounds=3
    )
    
    # 2. Generate test incident
    scenario = TestDataGenerator.generate_incident_scenario_1()
    
    # 3. Extract topology and timeline
    topology = TopologyExtractor.extract_sub_topology(
        scenario['topology'], 
        scenario['devices']
    )
    timeline = TimelineGenerator.generate_timeline(
        scenario['alerts']
    )
    
    # 4. Execute BiAn
    workflow = Bi