from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime
from vrca.configs.bian import BiAnConfig
class AgentBase(ABC):
    """
    Abstract base class for all BiAn agents
    Following the paper's hierarchical reasoning design
    """
    
    def __init__(self, config: BiAnConfig):
        self.config = config
        self.llm = None  # Will be initialized by subclasses
        
    @abstractmethod
    def get_system_prompt(self) -> str:
        """Get the system prompt for this agent"""
        pass
    
    @abstractmethod
    def get_few_shot_examples(self) -> List[Dict[str, str]]:
        """Get few-shot examples for this agent"""
        pass
    
    @abstractmethod
    async def execute(self, *args, **kwargs) -> Any:
        """Execute the agent's task"""
        pass
    
    def format_prompt(self, **kwargs) -> str:
        """Format the prompt with given parameters"""
        return self.get_system_prompt().format(**kwargs)

