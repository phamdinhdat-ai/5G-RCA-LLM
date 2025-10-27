from typing import List, Dict
import asyncio
import numpy as np
from scipy.special import softmax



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