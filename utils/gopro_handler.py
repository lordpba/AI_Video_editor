"""GoPro video handler for managing multi-file sequences."""

import os
import re
from pathlib import Path
from typing import List, Tuple, Optional
import ffmpeg


class GoProHandler:
    """Handle GoPro video sequences (GOPR*.MP4, GP*.MP4)."""
    
    # GoPro naming patterns
    GOPRO_PATTERNS = {
        'main': re.compile(r'GOPR(\d{4})\.MP4', re.IGNORECASE),
        'continuation': re.compile(r'GP(\d{2})(\d{4})\.MP4', re.IGNORECASE)
    }
    
    def __init__(self):
        """Initialize GoPro handler."""
        pass
    
    def is_gopro_file(self, filename: str) -> bool:
        """Check if filename matches GoPro pattern."""
        basename = os.path.basename(filename)
        for pattern in self.GOPRO_PATTERNS.values():
            if pattern.match(basename):
                return True
        return False
    
    def detect_sequences(self, file_paths: List[str]) -> List[List[str]]:
        """
        Detect GoPro sequences from list of files.
        
        Args:
            file_paths: List of video file paths
            
        Returns:
            List of sequences (each sequence is a list of ordered files)
        """
        sequences = {}
        standalone_files = []
        
        for file_path in file_paths:
            basename = os.path.basename(file_path)
            
            # Check for main file (GOPR)
            main_match = self.GOPRO_PATTERNS['main'].match(basename)
            if main_match:
                sequence_id = main_match.group(1)
                if sequence_id not in sequences:
                    sequences[sequence_id] = []
                sequences[sequence_id].append((0, file_path))  # (index, path)
                continue
            
            # Check for continuation file (GP)
            cont_match = self.GOPRO_PATTERNS['continuation'].match(basename)
            if cont_match:
                part_num = int(cont_match.group(1))
                sequence_id = cont_match.group(2)
                if sequence_id not in sequences:
                    sequences[sequence_id] = []
                sequences[sequence_id].append((part_num, file_path))
                continue
            
            # Not a GoPro file
            standalone_files.append([file_path])
        
        # Sort each sequence by index
        result = []
        for sequence_id, files in sequences.items():
            sorted_files = [path for _, path in sorted(files, key=lambda x: x[0])]
            result.append(sorted_files)
        
        # Add standalone files
        result.extend(standalone_files)
        
        return result
    
    def concatenate_sequence(
        self, 
        file_paths: List[str], 
        output_path: str,
        progress_callback: Optional[callable] = None
    ) -> str:
        """
        Concatenate GoPro sequence files into single video.
        
        Args:
            file_paths: Ordered list of video files in sequence
            output_path: Output file path
            progress_callback: Optional callback for progress updates
            
        Returns:
            Path to concatenated video
        """
        if len(file_paths) == 1:
            # No concatenation needed
            return file_paths[0]
        
        if progress_callback:
            progress_callback(f"Concatenating {len(file_paths)} GoPro files...", 0.0)
        
        # Create concat file list
        concat_file = Path(output_path).parent / "concat_list.txt"
        
        with open(concat_file, 'w') as f:
            for file_path in file_paths:
                # FFmpeg concat requires escaped paths
                escaped_path = file_path.replace('\\', '/').replace("'", "'\\''")
                f.write(f"file '{escaped_path}'\n")
        
        try:
            # Use FFmpeg concat demuxer (fast, no re-encoding)
            (
                ffmpeg
                .input(str(concat_file), format='concat', safe=0)
                .output(output_path, c='copy')
                .overwrite_output()
                .run(capture_stdout=True, capture_stderr=True)
            )
            
            if progress_callback:
                progress_callback("Concatenation complete!", 1.0)
            
            # Cleanup concat file
            concat_file.unlink()
            
            return output_path
            
        except ffmpeg.Error as e:
            error_msg = e.stderr.decode() if e.stderr else str(e)
            raise Exception(f"FFmpeg concatenation failed: {error_msg}")
    
    def get_sequence_name(self, file_paths: List[str]) -> str:
        """
        Get a name for the sequence based on first file.
        
        Args:
            file_paths: List of files in sequence
            
        Returns:
            Sequence name (e.g., "GOPR0123" or filename without extension)
        """
        if not file_paths:
            return "unknown"
        
        first_file = os.path.basename(file_paths[0])
        
        # Check for GoPro pattern
        main_match = self.GOPRO_PATTERNS['main'].match(first_file)
        if main_match:
            return f"GOPR{main_match.group(1)}"
        
        cont_match = self.GOPRO_PATTERNS['continuation'].match(first_file)
        if cont_match:
            return f"GOPR{cont_match.group(2)}"
        
        # Fallback: use filename without extension
        return Path(first_file).stem
    
    def get_total_duration(self, file_paths: List[str]) -> float:
        """
        Get total duration of video sequence.
        
        Args:
            file_paths: List of video files
            
        Returns:
            Total duration in seconds
        """
        total_duration = 0.0
        
        for file_path in file_paths:
            try:
                probe = ffmpeg.probe(file_path)
                duration = float(probe['format']['duration'])
                total_duration += duration
            except Exception as e:
                print(f"Warning: Could not get duration for {file_path}: {e}")
        
        return total_duration
