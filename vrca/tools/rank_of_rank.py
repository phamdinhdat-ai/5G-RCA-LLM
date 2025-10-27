from typing import List, Dict, Tuple
import numpy as np
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
import asyncio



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
