"""Base abstract class for video analyzers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Dict, Any


@dataclass
class VideoSegment:
    """Represents a video segment with start/end timestamps."""
    start_time: str  # Format: "HH:MM:SS.mmm"
    end_time: str    # Format: "HH:MM:SS.mmm"
    description: str
    confidence: Optional[float] = None
    tags: Optional[List[str]] = None


@dataclass
class AnalysisResult:
    """Result from video analysis."""
    segments: List[VideoSegment]
    total_tokens: int
    estimated_cost: float
    model_used: str
    analysis_time: float
    metadata: Optional[Dict[str, Any]] = None


class VideoAnalyzer(ABC):
    """Abstract base class for video analysis backends."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize analyzer with configuration.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        
    @abstractmethod
    def analyze_video(
        self, 
        video_path: str, 
        prompt: str,
        target_duration: Optional[int] = None,
        progress_callback: Optional[callable] = None
    ) -> AnalysisResult:
        """
        Analyze video and return segments.
        
        Args:
            video_path: Path to video file
            prompt: User prompt for analysis context
            target_duration: Target final video duration in seconds (optional)
            progress_callback: Callback function for progress updates
            
        Returns:
            AnalysisResult with identified segments
        """
        pass
    
    @abstractmethod
    def estimate_cost(self, video_path: str) -> Dict[str, Any]:
        """
        Estimate token usage and cost before analysis.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with estimated tokens and cost
        """
        pass
    
    @abstractmethod
    def validate_configuration(self) -> bool:
        """
        Validate analyzer configuration.
        
        Returns:
            True if configuration is valid
        """
        pass
