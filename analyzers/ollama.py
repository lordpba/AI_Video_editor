"""Ollama local video analyzer using frame extraction."""

import os
import time
import json
import base64
from typing import Dict, Any, Optional, List
from pathlib import Path
import cv2
import ollama
from .base import VideoAnalyzer, AnalysisResult, VideoSegment


class OllamaAnalyzer(VideoAnalyzer):
    """Ollama implementation using frame extraction for video analysis."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize Ollama analyzer."""
        super().__init__(config)
        self.model_name = config.get('model', 'llava:13b')
        self.base_url = config.get('base_url', 'http://localhost:11434')
        self.frame_rate = config.get('frame_rate', 1.0)  # frames per second
        self.scene_detection = config.get('scene_detection', True)
        
        # Initialize Ollama client
        try:
            self.client = ollama.Client(host=self.base_url)
        except Exception as e:
            raise ValueError(f"Failed to connect to Ollama: {e}")
    
    def validate_configuration(self) -> bool:
        """Validate Ollama configuration."""
        try:
            # Test connection and model availability
            models = self.client.list()
            model_names = [m['name'] for m in models.get('models', [])]
            
            # Check if requested model is available
            if not any(self.model_name in name for name in model_names):
                print(f"Warning: Model {self.model_name} not found. Available: {model_names}")
                return False
                
            return True
        except Exception as e:
            print(f"Ollama configuration error: {e}")
            return False
    
    def estimate_cost(self, video_path: str) -> Dict[str, Any]:
        """Estimate processing for Ollama (free but shows time estimate)."""
        import cv2
        
        # Get video info
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration_seconds = frame_count / fps if fps > 0 else 0
        cap.release()
        
        # Estimate frames to analyze
        num_frames = int(duration_seconds * self.frame_rate)
        
        # Rough time estimate (4 seconds per frame on typical GPU)
        estimated_time_minutes = (num_frames * 4) / 60
        
        return {
            'duration_seconds': duration_seconds,
            'frames_to_analyze': num_frames,
            'estimated_time_minutes': round(estimated_time_minutes, 1),
            'estimated_cost_usd': 0.0,  # Local = free
            'model': self.model_name,
            'warning': 'Long processing time' if estimated_time_minutes > 10 else None
        }
    
    def analyze_video(
        self,
        video_path: str,
        prompt: str,
        target_duration: Optional[int] = None,
        progress_callback: Optional[callable] = None
    ) -> AnalysisResult:
        """Analyze video using Ollama with frame extraction."""
        start_time = time.time()
        
        # Extract frames
        if progress_callback:
            progress_callback("Extracting frames from video...", 0.1)
        
        frames_info = self._extract_frames(video_path, progress_callback)
        
        if progress_callback:
            progress_callback(f"Analyzing {len(frames_info)} frames with Ollama...", 0.3)
        
        # Analyze frames
        frame_analyses = []
        for i, frame_info in enumerate(frames_info):
            if progress_callback:
                progress = 0.3 + (0.6 * (i / len(frames_info)))
                progress_callback(f"Analyzing frame {i+1}/{len(frames_info)}...", progress)
            
            analysis = self._analyze_frame(frame_info['path'], prompt)
            frame_analyses.append({
                'timestamp': frame_info['timestamp'],
                'analysis': analysis
            })
        
        # Aggregate results into segments
        if progress_callback:
            progress_callback("Aggregating results...", 0.9)
        
        segments = self._aggregate_frames_to_segments(frame_analyses, target_duration)
        
        # Cleanup temporary frames
        for frame_info in frames_info:
            try:
                os.remove(frame_info['path'])
            except:
                pass
        
        analysis_time = time.time() - start_time
        
        if progress_callback:
            progress_callback("Analysis complete!", 1.0)
        
        return AnalysisResult(
            segments=segments,
            total_tokens=0,  # Local model, no token tracking
            estimated_cost=0.0,
            model_used=self.model_name,
            analysis_time=analysis_time,
            metadata={
                'frames_analyzed': len(frames_info),
                'frame_rate': self.frame_rate
            }
        )
    
    def _extract_frames(self, video_path: str, progress_callback: Optional[callable] = None) -> List[Dict]:
        """Extract frames from video at specified rate."""
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Calculate frame interval
        frame_interval = int(fps / self.frame_rate) if self.frame_rate > 0 else int(fps)
        
        frames_info = []
        frame_idx = 0
        temp_dir = Path("temp_frames")
        temp_dir.mkdir(exist_ok=True)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Extract frame at intervals
            if frame_idx % frame_interval == 0:
                timestamp = frame_idx / fps
                frame_path = temp_dir / f"frame_{frame_idx:06d}.jpg"
                cv2.imwrite(str(frame_path), frame)
                
                frames_info.append({
                    'path': str(frame_path),
                    'timestamp': timestamp,
                    'timestamp_str': self._seconds_to_timestamp(timestamp)
                })
            
            frame_idx += 1
        
        cap.release()
        return frames_info
    
    def _analyze_frame(self, frame_path: str, user_prompt: str) -> str:
        """Analyze a single frame with Ollama."""
        # Read image
        with open(frame_path, 'rb') as f:
            image_data = f.read()
        
        # Build prompt
        prompt = f"""Analyze this frame from an ASMR model building video.

Context: {user_prompt}

Describe what's happening in this frame. Focus on:
- Visual quality and composition
- What's being shown or done
- Any notable sounds that might be present
- Whether this would be a good segment for the final video

Keep response brief and specific."""
        
        try:
            response = self.client.chat(
                model=self.model_name,
                messages=[{
                    'role': 'user',
                    'content': prompt,
                    'images': [image_data]
                }]
            )
            return response['message']['content']
        except Exception as e:
            print(f"Frame analysis error: {e}")
            return "Analysis failed"
    
    def _aggregate_frames_to_segments(
        self, 
        frame_analyses: List[Dict],
        target_duration: Optional[int] = None
    ) -> List[VideoSegment]:
        """Aggregate frame analyses into coherent segments."""
        # Simple aggregation: group consecutive "good" frames
        segments = []
        current_segment_start = None
        current_segment_frames = []
        
        # Keywords indicating good content
        good_keywords = ['interesting', 'clear', 'good', 'detailed', 'precise', 'smooth']
        bad_keywords = ['blurry', 'unclear', 'poor', 'dark', 'noise']
        
        for i, frame_data in enumerate(frame_analyses):
            analysis_text = frame_data['analysis'].lower()
            
            # Simple scoring
            score = sum(1 for kw in good_keywords if kw in analysis_text)
            score -= sum(1 for kw in bad_keywords if kw in analysis_text)
            
            is_good = score > 0
            
            if is_good:
                if current_segment_start is None:
                    current_segment_start = frame_data['timestamp']
                current_segment_frames.append(frame_data)
            else:
                # End current segment if exists
                if current_segment_start is not None and len(current_segment_frames) >= 2:
                    # Create segment
                    end_timestamp = current_segment_frames[-1]['timestamp']
                    
                    # Aggregate descriptions
                    description = f"Segment with {len(current_segment_frames)} good frames"
                    
                    segments.append(VideoSegment(
                        start_time=self._seconds_to_timestamp(current_segment_start),
                        end_time=self._seconds_to_timestamp(end_timestamp),
                        description=description
                    ))
                
                current_segment_start = None
                current_segment_frames = []
        
        # Add final segment if exists
        if current_segment_start is not None and len(current_segment_frames) >= 2:
            end_timestamp = current_segment_frames[-1]['timestamp']
            segments.append(VideoSegment(
                start_time=self._seconds_to_timestamp(current_segment_start),
                end_time=self._seconds_to_timestamp(end_timestamp),
                description=f"Final segment with {len(current_segment_frames)} frames"
            ))
        
        return segments
    
    def _seconds_to_timestamp(self, seconds: float) -> str:
        """Convert seconds to HH:MM:SS.mmm format."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"
