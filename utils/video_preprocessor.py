"""Video preprocessing for compression and optimization."""

import os
import tempfile
from pathlib import Path
from typing import Optional, Tuple
import ffmpeg
import cv2


class VideoPreprocessor:
    """Preprocess videos for analysis (compression, format conversion)."""
    
    # Max file size for Gemini API (2GB)
    MAX_FILE_SIZE_BYTES = 2 * 1024 * 1024 * 1024
    
    def __init__(self):
        """Initialize video preprocessor."""
        pass
    
    def needs_compression(self, video_path: str) -> bool:
        """Check if video needs compression."""
        file_size = os.path.getsize(video_path)
        return file_size > self.MAX_FILE_SIZE_BYTES
    
    def get_video_info(self, video_path: str) -> dict:
        """Get video metadata."""
        try:
            probe = ffmpeg.probe(video_path)
            video_stream = next(
                (stream for stream in probe['streams'] if stream['codec_type'] == 'video'),
                None
            )
            audio_stream = next(
                (stream for stream in probe['streams'] if stream['codec_type'] == 'audio'),
                None
            )
            
            return {
                'duration': float(probe['format']['duration']),
                'size_bytes': int(probe['format']['size']),
                'size_mb': int(probe['format']['size']) / (1024 * 1024),
                'width': int(video_stream['width']) if video_stream else 0,
                'height': int(video_stream['height']) if video_stream else 0,
                'fps': eval(video_stream['r_frame_rate']) if video_stream else 0,
                'video_codec': video_stream['codec_name'] if video_stream else None,
                'audio_codec': audio_stream['codec_name'] if audio_stream else None,
                'bitrate': int(probe['format'].get('bit_rate', 0))
            }
        except Exception as e:
            raise Exception(f"Failed to get video info: {e}")
    
    def compress_for_analysis(
        self,
        video_path: str,
        output_path: Optional[str] = None,
        progress_callback: Optional[callable] = None
    ) -> str:
        """
        Compress video for API analysis while maintaining visual quality.
        
        Args:
            video_path: Input video path
            output_path: Output path (temp file if None)
            progress_callback: Progress callback function
            
        Returns:
            Path to compressed video
        """
        if output_path is None:
            # Create temp file
            temp_dir = Path("temp_videos")
            temp_dir.mkdir(exist_ok=True)
            output_path = str(temp_dir / f"compressed_{Path(video_path).name}")
        
        if progress_callback:
            progress_callback("Compressing video for analysis...", 0.0)
        
        try:
            # Compress with CRF 23 (good quality/size balance)
            # Keep audio as-is (important for ASMR)
            (
                ffmpeg
                .input(video_path)
                .output(
                    output_path,
                    vcodec='libx264',
                    crf=23,
                    preset='medium',
                    acodec='copy',  # Don't re-encode audio
                    **{'movflags': '+faststart'}  # Web optimization
                )
                .overwrite_output()
                .run(capture_stdout=True, capture_stderr=True, quiet=True)
            )
            
            if progress_callback:
                # Check compression ratio
                original_size = os.path.getsize(video_path) / (1024 * 1024)
                compressed_size = os.path.getsize(output_path) / (1024 * 1024)
                ratio = (1 - compressed_size / original_size) * 100
                progress_callback(
                    f"Compressed {original_size:.1f}MB → {compressed_size:.1f}MB ({ratio:.1f}% smaller)",
                    1.0
                )
            
            return output_path
            
        except ffmpeg.Error as e:
            error_msg = e.stderr.decode() if e.stderr else str(e)
            raise Exception(f"Video compression failed: {error_msg}")
    
    def extract_preview_clip(
        self,
        video_path: str,
        start_time: float = 0,
        duration: float = 30,
        output_path: Optional[str] = None
    ) -> str:
        """
        Extract preview clip from video.
        
        Args:
            video_path: Input video
            start_time: Start time in seconds
            duration: Clip duration in seconds
            output_path: Output path
            
        Returns:
            Path to preview clip
        """
        if output_path is None:
            temp_dir = Path("temp_videos")
            temp_dir.mkdir(exist_ok=True)
            output_path = str(temp_dir / f"preview_{Path(video_path).name}")
        
        try:
            (
                ffmpeg
                .input(video_path, ss=start_time, t=duration)
                .output(output_path, c='copy')
                .overwrite_output()
                .run(capture_stdout=True, capture_stderr=True, quiet=True)
            )
            return output_path
        except ffmpeg.Error as e:
            error_msg = e.stderr.decode() if e.stderr else str(e)
            raise Exception(f"Preview extraction failed: {error_msg}")
    
    def validate_video(self, video_path: str) -> Tuple[bool, str]:
        """
        Validate video file.
        
        Returns:
            (is_valid, error_message)
        """
        # Check file exists
        if not os.path.exists(video_path):
            return False, "File does not exist"
        
        # Check file size
        file_size = os.path.getsize(video_path)
        if file_size == 0:
            return False, "File is empty"
        
        # Try to probe video
        try:
            probe = ffmpeg.probe(video_path)
            
            # Check for video stream
            has_video = any(
                stream['codec_type'] == 'video' 
                for stream in probe['streams']
            )
            
            if not has_video:
                return False, "No video stream found"
            
            return True, ""
            
        except ffmpeg.Error as e:
            return False, f"Invalid video file: {e}"
    
    def detect_gpu_encoder(self) -> Optional[str]:
        """
        Detect available GPU encoder.
        
        Returns:
            Encoder name or None
        """
        encoders_to_test = [
            'h264_nvenc',  # NVIDIA
            'hevc_nvenc',  # NVIDIA HEVC
            'h264_amf',    # AMD
            'h264_qsv',    # Intel Quick Sync
        ]
        
        for encoder in encoders_to_test:
            try:
                # Test encoder availability
                test_input = ffmpeg.input('color=c=black:s=256x256:d=1', f='lavfi')
                test_output = test_input.output('pipe:', vcodec=encoder, format='null')
                test_output.run(capture_stdout=True, capture_stderr=True, quiet=True)
                return encoder
            except:
                continue
        
        return None  # Fallback to CPU encoding
