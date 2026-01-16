"""Gemini 3 API video analyzer."""

import os
import time
import json
from typing import Dict, Any, Optional, List
import google.generativeai as genai
from .base import VideoAnalyzer, AnalysisResult, VideoSegment


class GeminiAnalyzer(VideoAnalyzer):
    """Gemini 3 API implementation for video analysis."""
    
    # Pricing per 1M tokens (as of 2026, adjust if needed)
    PRICING = {
        'gemini-3-flash': {
            'input_video_per_second': 0.000035,  # Approximate
            'input_text': 0.00001,
            'output_text': 0.00003
        },
        'gemini-3-pro': {
            'input_video_per_second': 0.000525,  # Approximate
            'input_text': 0.0001,
            'output_text': 0.0003
        }
    }
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize Gemini analyzer."""
        super().__init__(config)
        self.api_key = config.get('api_key')
        self.model_name = config.get('model', 'gemini-3-flash')
        
        if not self.api_key:
            raise ValueError("Gemini API key is required")
            
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(self.model_name)
        
    def validate_configuration(self) -> bool:
        """Validate Gemini configuration."""
        try:
            # Test API key with a simple request
            genai.list_models()
            return True
        except Exception as e:
            print(f"Gemini configuration error: {e}")
            return False
    
    def estimate_cost(self, video_path: str) -> Dict[str, Any]:
        """Estimate cost for video analysis."""
        import cv2
        
        # Get video duration
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration_seconds = frame_count / fps if fps > 0 else 0
        cap.release()
        
        # Get file size
        file_size_mb = os.path.getsize(video_path) / (1024 * 1024)
        
        # Estimate tokens
        pricing = self.PRICING.get(self.model_name, self.PRICING['gemini-3-flash'])
        video_cost = duration_seconds * pricing['input_video_per_second']
        
        # Assume ~500 tokens for prompt and ~1000 for response
        prompt_cost = 500 * pricing['input_text'] / 1_000_000
        response_cost = 1000 * pricing['output_text'] / 1_000_000
        
        total_cost = video_cost + prompt_cost + response_cost
        
        return {
            'duration_seconds': duration_seconds,
            'file_size_mb': file_size_mb,
            'estimated_tokens': int(duration_seconds * 100),  # Rough estimate
            'estimated_cost_usd': round(total_cost, 4),
            'model': self.model_name,
            'warning': 'High cost!' if total_cost > 2.0 else None
        }
    
    def analyze_video(
        self,
        video_path: str,
        prompt: str,
        target_duration: Optional[int] = None,
        progress_callback: Optional[callable] = None
    ) -> AnalysisResult:
        """Analyze video using Gemini 3 API."""
        start_time = time.time()
        
        if progress_callback:
            progress_callback("Uploading video to Gemini...", 0.1)
        
        # Upload video file
        try:
            video_file = genai.upload_file(path=video_path)
            if progress_callback:
                progress_callback("Video uploaded, analyzing...", 0.3)
        except Exception as e:
            raise Exception(f"Failed to upload video: {e}")
        
        # Construct analysis prompt
        analysis_prompt = self._build_prompt(prompt, target_duration)
        
        if progress_callback:
            progress_callback("Sending analysis request...", 0.5)
        
        # Generate response
        try:
            response = self.model.generate_content(
                [video_file, analysis_prompt],
                request_options={"timeout": 600}  # 10 min timeout
            )
            
            if progress_callback:
                progress_callback("Processing response...", 0.8)
                
        except Exception as e:
            raise Exception(f"Gemini analysis failed: {e}")
        
        # Parse response
        segments = self._parse_response(response.text)
        
        # Calculate metrics
        analysis_time = time.time() - start_time
        
        # Estimate token usage from response metadata
        try:
            total_tokens = response.usage_metadata.total_token_count
            prompt_tokens = response.usage_metadata.prompt_token_count
            candidate_tokens = response.usage_metadata.candidates_token_count
        except:
            # Fallback estimation
            total_tokens = len(response.text) * 2
            
        # Calculate cost
        pricing = self.PRICING.get(self.model_name, self.PRICING['gemini-3-flash'])
        estimated_cost = (total_tokens * pricing['input_text']) / 1_000_000
        
        if progress_callback:
            progress_callback("Analysis complete!", 1.0)
        
        return AnalysisResult(
            segments=segments,
            total_tokens=total_tokens,
            estimated_cost=estimated_cost,
            model_used=self.model_name,
            analysis_time=analysis_time,
            metadata={
                'response_text': response.text,
                'video_file_uri': video_file.uri if hasattr(video_file, 'uri') else None
            }
        )
    
    def _build_prompt(self, user_prompt: str, target_duration: Optional[int]) -> str:
        """Build complete analysis prompt."""
        base_prompt = f"""Analyze this video and identify the best segments for a final edited video.

Context and Requirements:
{user_prompt}

"""
        
        if target_duration:
            base_prompt += f"Target final video duration: approximately {target_duration} seconds.\n\n"
        
        base_prompt += """Instructions:
1. Identify key segments with interesting content, good audio, and smooth visuals
2. Focus on narrative flow and ASMR sound quality
3. Avoid segments with long silences, poor lighting, or unclear audio
4. Provide timestamps in HH:MM:SS.mmm format

Return your analysis in this JSON format:
{
  "segments": [
    {
      "start_time": "00:01:23.500",
      "end_time": "00:02:45.200",
      "description": "Brief description of why this segment is good",
      "tags": ["optional", "tags"]
    }
  ],
  "summary": "Overall analysis summary"
}

Provide ONLY the JSON, no additional text."""
        
        return base_prompt
    
    def _parse_response(self, response_text: str) -> List[VideoSegment]:
        """Parse Gemini response to extract segments."""
        try:
            # Try to extract JSON from response
            # Gemini might add markdown code blocks
            text = response_text.strip()
            
            # Remove markdown code blocks if present
            if text.startswith('```json'):
                text = text[7:]
            if text.startswith('```'):
                text = text[3:]
            if text.endswith('```'):
                text = text[:-3]
            
            text = text.strip()
            
            # Parse JSON
            data = json.loads(text)
            
            segments = []
            for seg in data.get('segments', []):
                segments.append(VideoSegment(
                    start_time=seg['start_time'],
                    end_time=seg['end_time'],
                    description=seg.get('description', ''),
                    tags=seg.get('tags', [])
                ))
            
            return segments
            
        except json.JSONDecodeError as e:
            # Fallback: try to extract timestamps manually
            print(f"JSON parse error: {e}")
            print(f"Response text: {response_text}")
            return []
