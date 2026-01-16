"""Segment extraction from videos based on timeline."""

import os
import json
from pathlib import Path
from typing import List, Optional, Dict, Any
from dataclasses import asdict
import ffmpeg
from analyzers.base import VideoSegment


class SegmentExtractor:
    """Extract video segments based on timeline."""
    
    def __init__(self, gpu_encoder: Optional[str] = None):
        """
        Initialize segment extractor.
        
        Args:
            gpu_encoder: GPU encoder to use (e.g., 'h264_nvenc'), None for auto-detect
        """
        self.gpu_encoder = gpu_encoder or self._detect_gpu_encoder()
    
    def extract_segments(
        self,
        video_path: str,
        segments: List[VideoSegment],
        output_dir: str,
        margin_seconds: float = 0,
        preserve_quality: bool = True,
        progress_callback: Optional[callable] = None
    ) -> Dict[str, Any]:
        """
        Extract video segments to individual files.
        
        Args:
            video_path: Source video path
            segments: List of segments to extract
            output_dir: Output directory
            margin_seconds: Margin to add before/after each segment
            preserve_quality: Use stream copy or re-encode
            progress_callback: Progress callback
            
        Returns:
            Dictionary with extraction results
        """
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Apply margins and validate segments
        adjusted_segments = self._apply_margins(segments, margin_seconds, video_path)
        
        # Extract each segment
        extracted_files = []
        total = len(adjusted_segments)
        
        for i, segment in enumerate(adjusted_segments):
            if progress_callback:
                progress = (i + 1) / total
                progress_callback(f"Extracting segment {i+1}/{total}...", progress)
            
            output_file = output_path / f"segment_{i+1:03d}.mp4"
            
            try:
                self._extract_single_segment(
                    video_path,
                    segment,
                    str(output_file),
                    preserve_quality
                )
                
                extracted_files.append({
                    'file': str(output_file),
                    'start_time': segment.start_time,
                    'end_time': segment.end_time,
                    'description': segment.description
                })
                
            except Exception as e:
                print(f"Warning: Failed to extract segment {i+1}: {e}")
        
        # Generate timeline JSON
        timeline_file = output_path / "timeline.json"
        self._save_timeline(adjusted_segments, timeline_file)
        
        # Generate FFmpeg script
        self._generate_scripts(video_path, adjusted_segments, output_path, preserve_quality)
        
        if progress_callback:
            progress_callback(f"Extracted {len(extracted_files)} segments!", 1.0)
        
        return {
            'extracted_files': extracted_files,
            'timeline_file': str(timeline_file),
            'output_directory': str(output_path)
        }
    
    def _extract_single_segment(
        self,
        video_path: str,
        segment: VideoSegment,
        output_file: str,
        preserve_quality: bool
    ):
        """Extract a single segment from video."""
        start_seconds = self._timestamp_to_seconds(segment.start_time)
        end_seconds = self._timestamp_to_seconds(segment.end_time)
        duration = end_seconds - start_seconds
        
        if preserve_quality and self.gpu_encoder is None:
            # Use stream copy (fastest, lossless)
            (
                ffmpeg
                .input(video_path, ss=start_seconds, t=duration)
                .output(output_file, c='copy', avoid_negative_ts='make_zero')
                .overwrite_output()
                .run(capture_stdout=True, capture_stderr=True, quiet=True)
            )
        elif preserve_quality and self.gpu_encoder:
            # GPU-accelerated re-encode with high quality
            (
                ffmpeg
                .input(video_path, ss=start_seconds, t=duration)
                .output(
                    output_file,
                    vcodec=self.gpu_encoder,
                    preset='slow',
                    **{'b:v': '20M'},  # High bitrate for quality
                    acodec='copy',  # Don't re-encode audio (important for ASMR)
                    avoid_negative_ts='make_zero'
                )
                .overwrite_output()
                .run(capture_stdout=True, capture_stderr=True, quiet=True)
            )
        else:
            # CPU re-encode with high quality
            (
                ffmpeg
                .input(video_path, ss=start_seconds, t=duration)
                .output(
                    output_file,
                    vcodec='libx264',
                    crf=18,  # Very high quality
                    preset='slow',
                    acodec='copy',
                    avoid_negative_ts='make_zero'
                )
                .overwrite_output()
                .run(capture_stdout=True, capture_stderr=True, quiet=True)
            )
    
    def _apply_margins(
        self,
        segments: List[VideoSegment],
        margin_seconds: float,
        video_path: str
    ) -> List[VideoSegment]:
        """Apply time margins to segments and validate."""
        # Get video duration
        try:
            probe = ffmpeg.probe(video_path)
            video_duration = float(probe['format']['duration'])
        except:
            video_duration = float('inf')
        
        adjusted = []
        for segment in segments:
            start_sec = max(0, self._timestamp_to_seconds(segment.start_time) - margin_seconds)
            end_sec = min(video_duration, self._timestamp_to_seconds(segment.end_time) + margin_seconds)
            
            adjusted.append(VideoSegment(
                start_time=self._seconds_to_timestamp(start_sec),
                end_time=self._seconds_to_timestamp(end_sec),
                description=segment.description,
                confidence=segment.confidence,
                tags=segment.tags
            ))
        
        # Remove overlaps
        adjusted = self._remove_overlaps(adjusted)
        
        return adjusted
    
    def _remove_overlaps(self, segments: List[VideoSegment]) -> List[VideoSegment]:
        """Remove overlapping segments, keeping earlier ones."""
        if not segments:
            return []
        
        # Sort by start time
        sorted_segments = sorted(
            segments,
            key=lambda s: self._timestamp_to_seconds(s.start_time)
        )
        
        result = [sorted_segments[0]]
        
        for segment in sorted_segments[1:]:
            last_end = self._timestamp_to_seconds(result[-1].end_time)
            current_start = self._timestamp_to_seconds(segment.start_time)
            
            if current_start >= last_end:
                # No overlap
                result.append(segment)
            else:
                # Overlap: extend previous segment if current ends later
                current_end = self._timestamp_to_seconds(segment.end_time)
                if current_end > last_end:
                    result[-1].end_time = segment.end_time
        
        return result
    
    def _save_timeline(self, segments: List[VideoSegment], output_file: Path):
        """Save timeline to JSON file."""
        timeline_data = {
            'segments': [
                {
                    'start_time': seg.start_time,
                    'end_time': seg.end_time,
                    'description': seg.description,
                    'tags': seg.tags or []
                }
                for seg in segments
            ]
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(timeline_data, f, indent=2, ensure_ascii=False)
    
    def _generate_scripts(
        self,
        video_path: str,
        segments: List[VideoSegment],
        output_dir: Path,
        preserve_quality: bool
    ):
        """Generate executable FFmpeg scripts."""
        # Windows batch script
        bat_file = output_dir / "cut_script.bat"
        with open(bat_file, 'w') as f:
            f.write("@echo off\n")
            f.write(f"REM Video segmentation script\n")
            f.write(f"REM Source: {video_path}\n\n")
            
            for i, segment in enumerate(segments):
                start = self._timestamp_to_seconds(segment.start_time)
                end = self._timestamp_to_seconds(segment.end_time)
                duration = end - start
                output = f"segment_{i+1:03d}.mp4"
                
                if preserve_quality:
                    cmd = f'ffmpeg -ss {start} -t {duration} -i "{video_path}" -c copy "{output}"\n'
                else:
                    cmd = f'ffmpeg -ss {start} -t {duration} -i "{video_path}" -c:v libx264 -crf 18 -c:a copy "{output}"\n'
                
                f.write(cmd)
        
        # Linux/Mac shell script
        sh_file = output_dir / "cut_script.sh"
        with open(sh_file, 'w') as f:
            f.write("#!/bin/bash\n")
            f.write(f"# Video segmentation script\n")
            f.write(f"# Source: {video_path}\n\n")
            
            for i, segment in enumerate(segments):
                start = self._timestamp_to_seconds(segment.start_time)
                end = self._timestamp_to_seconds(segment.end_time)
                duration = end - start
                output = f"segment_{i+1:03d}.mp4"
                
                if preserve_quality:
                    cmd = f'ffmpeg -ss {start} -t {duration} -i "{video_path}" -c copy "{output}"\n'
                else:
                    cmd = f'ffmpeg -ss {start} -t {duration} -i "{video_path}" -c:v libx264 -crf 18 -c:a copy "{output}"\n'
                
                f.write(cmd)
        
        # Make shell script executable (on Unix systems)
        try:
            os.chmod(sh_file, 0o755)
        except:
            pass
    
    def _timestamp_to_seconds(self, timestamp: str) -> float:
        """Convert HH:MM:SS.mmm to seconds."""
        try:
            parts = timestamp.split(':')
            hours = int(parts[0])
            minutes = int(parts[1])
            seconds = float(parts[2])
            return hours * 3600 + minutes * 60 + seconds
        except:
            return 0.0
    
    def _seconds_to_timestamp(self, seconds: float) -> str:
        """Convert seconds to HH:MM:SS.mmm."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"
    
    def _detect_gpu_encoder(self) -> Optional[str]:
        """Detect available GPU encoder."""
        encoders_to_test = ['h264_nvenc', 'hevc_nvenc', 'h264_amf', 'h264_qsv']
        
        for encoder in encoders_to_test:
            try:
                test_input = ffmpeg.input('color=c=black:s=256x256:d=1', f='lavfi')
                test_output = test_input.output('pipe:', vcodec=encoder, format='null')
                test_output.run(capture_stdout=True, capture_stderr=True, quiet=True)
                return encoder
            except:
                continue
        
        return None
