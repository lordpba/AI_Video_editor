"""CustomTkinter GUI for AI Video Editor."""

import os
import threading
from pathlib import Path
from typing import Optional, List
import customtkinter as ctk
from tkinter import filedialog, messagebox
from utils.config_manager import ConfigManager
from utils.gopro_handler import GoProHandler
from utils.video_preprocessor import VideoPreprocessor
from utils.segment_extractor import SegmentExtractor
from analyzers import GeminiAnalyzer, OllamaAnalyzer


class VideoEditorGUI:
    """Main GUI application for AI Video Editor."""
    
    def __init__(self):
        """Initialize GUI."""
        # Initialize managers
        self.config = ConfigManager()
        self.config.create_default_templates()
        
        self.gopro_handler = GoProHandler()
        self.preprocessor = VideoPreprocessor()
        self.extractor = SegmentExtractor()
        
        # State
        self.selected_videos: List[str] = []
        self.processing = False
        
        # Create main window
        self.root = ctk.CTk()
        self.root.title("AI Video Editor - ASMR Content")
        self.root.geometry("900x750")
        
        # Set theme
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        
        self._create_widgets()
        self._load_settings()
    
    def _create_widgets(self):
        """Create GUI widgets."""
        # Main container
        main_frame = ctk.CTkFrame(self.root)
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Title
        title = ctk.CTkLabel(
            main_frame,
            text="AI Video Editor for ASMR Content",
            font=("Arial", 24, "bold")
        )
        title.pack(pady=10)
        
        # Backend Selection
        backend_frame = ctk.CTkFrame(main_frame)
        backend_frame.pack(fill="x", padx=10, pady=5)
        
        ctk.CTkLabel(backend_frame, text="Backend:", font=("Arial", 12, "bold")).pack(side="left", padx=5)
        
        self.backend_var = ctk.StringVar(value="gemini")
        gemini_radio = ctk.CTkRadioButton(
            backend_frame,
            text="Gemini 3 (Cloud)",
            variable=self.backend_var,
            value="gemini",
            command=self._on_backend_change
        )
        gemini_radio.pack(side="left", padx=10)
        
        ollama_radio = ctk.CTkRadioButton(
            backend_frame,
            text="Ollama (Local)",
            variable=self.backend_var,
            value="ollama",
            command=self._on_backend_change
        )
        ollama_radio.pack(side="left", padx=10)
        
        # Model Selection
        model_frame = ctk.CTkFrame(main_frame)
        model_frame.pack(fill="x", padx=10, pady=5)
        
        ctk.CTkLabel(model_frame, text="Model:", font=("Arial", 12, "bold")).pack(side="left", padx=5)
        
        # Gemini model selector
        self.gemini_model_var = ctk.StringVar(value="gemini-3-flash")
        self.gemini_combo = ctk.CTkComboBox(
            model_frame,
            variable=self.gemini_model_var,
            values=["gemini-3-flash", "gemini-3-pro"],
            width=200
        )
        self.gemini_combo.pack(side="left", padx=10)
        
        # Ollama model entry
        self.ollama_model_var = ctk.StringVar(value="llava:13b")
        self.ollama_entry = ctk.CTkEntry(
            model_frame,
            textvariable=self.ollama_model_var,
            width=200,
            placeholder_text="e.g., llava:13b, llama3.2-vision:90b"
        )
        self.ollama_entry.pack(side="left", padx=10)
        self.ollama_entry.pack_forget()  # Hide initially
        
        # API Key (for Gemini)
        api_frame = ctk.CTkFrame(main_frame)
        api_frame.pack(fill="x", padx=10, pady=5)
        
        ctk.CTkLabel(api_frame, text="API Key:", font=("Arial", 12, "bold")).pack(side="left", padx=5)
        
        self.api_key_var = ctk.StringVar()
        self.api_key_entry = ctk.CTkEntry(
            api_frame,
            textvariable=self.api_key_var,
            width=400,
            show="*",
            placeholder_text="Enter Gemini API key"
        )
        self.api_key_entry.pack(side="left", padx=10)
        
        save_key_btn = ctk.CTkButton(
            api_frame,
            text="Save",
            width=60,
            command=self._save_api_key
        )
        save_key_btn.pack(side="left", padx=5)
        
        # Video Selection
        video_frame = ctk.CTkFrame(main_frame)
        video_frame.pack(fill="x", padx=10, pady=5)
        
        ctk.CTkLabel(video_frame, text="Video Files:", font=("Arial", 12, "bold")).pack(anchor="w", padx=5)
        
        video_btn_frame = ctk.CTkFrame(video_frame)
        video_btn_frame.pack(fill="x", padx=5, pady=5)
        
        select_btn = ctk.CTkButton(
            video_btn_frame,
            text="Select Videos",
            command=self._select_videos
        )
        select_btn.pack(side="left", padx=5)
        
        clear_btn = ctk.CTkButton(
            video_btn_frame,
            text="Clear",
            width=80,
            command=self._clear_videos
        )
        clear_btn.pack(side="left", padx=5)
        
        self.video_label = ctk.CTkLabel(
            video_frame,
            text="No videos selected",
            anchor="w"
        )
        self.video_label.pack(fill="x", padx=5, pady=2)
        
        # Prompt Section
        prompt_frame = ctk.CTkFrame(main_frame)
        prompt_frame.pack(fill="both", expand=True, padx=10, pady=5)
        
        prompt_header = ctk.CTkFrame(prompt_frame)
        prompt_header.pack(fill="x", padx=5, pady=5)
        
        ctk.CTkLabel(prompt_header, text="Analysis Prompt:", font=("Arial", 12, "bold")).pack(side="left")
        
        # Template buttons
        self.template_var = ctk.StringVar()
        templates = self.config.list_templates()
        template_names = [t['name'] for t in templates]
        
        if template_names:
            template_combo = ctk.CTkComboBox(
                prompt_header,
                variable=self.template_var,
                values=template_names,
                width=200,
                command=self._load_template
            )
            template_combo.pack(side="right", padx=5)
            ctk.CTkLabel(prompt_header, text="Template:").pack(side="right", padx=5)
        
        save_template_btn = ctk.CTkButton(
            prompt_header,
            text="Save as Template",
            width=120,
            command=self._save_template
        )
        save_template_btn.pack(side="right", padx=5)
        
        self.prompt_text = ctk.CTkTextbox(prompt_frame, height=120)
        self.prompt_text.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Default prompt
        default_prompt = """Analyze this ASMR model car assembly video. Identify segments with interesting sounds, smooth movements, and clear details. Avoid long silences or poor quality sections. Target a compelling 3-5 minute final video."""
        self.prompt_text.insert("1.0", default_prompt)
        
        # Settings
        settings_frame = ctk.CTkFrame(main_frame)
        settings_frame.pack(fill="x", padx=10, pady=5)
        
        # Margin slider
        margin_frame = ctk.CTkFrame(settings_frame)
        margin_frame.pack(side="left", fill="x", expand=True, padx=5)
        
        self.margin_var = ctk.DoubleVar(value=2.0)
        self.margin_label = ctk.CTkLabel(margin_frame, text="Cut Margin: 2.0s")
        self.margin_label.pack(side="left", padx=5)
        
        margin_slider = ctk.CTkSlider(
            margin_frame,
            from_=0,
            to=5,
            variable=self.margin_var,
            command=self._update_margin_label
        )
        margin_slider.pack(side="left", fill="x", expand=True, padx=5)
        
        # Cost Estimate
        self.cost_label = ctk.CTkLabel(
            settings_frame,
            text="Cost: Calculate first",
            font=("Arial", 11)
        )
        self.cost_label.pack(side="right", padx=10)
        
        estimate_btn = ctk.CTkButton(
            settings_frame,
            text="Estimate Cost",
            width=120,
            command=self._estimate_cost
        )
        estimate_btn.pack(side="right", padx=5)
        
        # Progress Section
        progress_frame = ctk.CTkFrame(main_frame)
        progress_frame.pack(fill="x", padx=10, pady=5)
        
        self.progress_label = ctk.CTkLabel(
            progress_frame,
            text="Ready",
            anchor="w"
        )
        self.progress_label.pack(fill="x", padx=5, pady=2)
        
        self.progress_bar = ctk.CTkProgressBar(progress_frame)
        self.progress_bar.pack(fill="x", padx=5, pady=5)
        self.progress_bar.set(0)
        
        # Action Buttons
        button_frame = ctk.CTkFrame(main_frame)
        button_frame.pack(fill="x", padx=10, pady=10)
        
        self.process_btn = ctk.CTkButton(
            button_frame,
            text="Analyze and Extract Segments",
            height=40,
            font=("Arial", 14, "bold"),
            command=self._start_processing
        )
        self.process_btn.pack(side="left", fill="x", expand=True, padx=5)
        
        self.cancel_btn = ctk.CTkButton(
            button_frame,
            text="Cancel",
            height=40,
            width=100,
            fg_color="red",
            command=self._cancel_processing,
            state="disabled"
        )
        self.cancel_btn.pack(side="left", padx=5)
    
    def _on_backend_change(self):
        """Handle backend selection change."""
        backend = self.backend_var.get()
        
        if backend == "gemini":
            self.gemini_combo.pack(side="left", padx=10)
            self.ollama_entry.pack_forget()
            self.api_key_entry.configure(state="normal")
        else:
            self.ollama_entry.pack(side="left", padx=10)
            self.gemini_combo.pack_forget()
            self.api_key_entry.configure(state="disabled")
    
    def _save_api_key(self):
        """Save API key to config."""
        key = self.api_key_var.get()
        if key:
            self.config.set_api_key(key, 'gemini')
            messagebox.showinfo("Success", "API key saved!")
    
    def _select_videos(self):
        """Select video files."""
        last_dir = self.config.get_setting('last_video_directory')
        
        files = filedialog.askopenfilenames(
            title="Select Video Files",
            initialdir=last_dir,
            filetypes=[
                ("Video files", "*.mp4 *.MP4 *.mov *.MOV *.avi *.AVI"),
                ("All files", "*.*")
            ]
        )
        
        if files:
            self.selected_videos = list(files)
            self.config.set_setting('last_video_directory', str(Path(files[0]).parent))
            self._update_video_label()
    
    def _clear_videos(self):
        """Clear selected videos."""
        self.selected_videos = []
        self._update_video_label()
    
    def _update_video_label(self):
        """Update video selection label."""
        if not self.selected_videos:
            self.video_label.configure(text="No videos selected")
        else:
            # Detect GoPro sequences
            sequences = self.gopro_handler.detect_sequences(self.selected_videos)
            text = f"{len(self.selected_videos)} file(s) selected"
            if len(sequences) < len(self.selected_videos):
                text += f" ({len(sequences)} sequence(s) detected)"
            self.video_label.configure(text=text)
    
    def _update_margin_label(self, value):
        """Update margin label."""
        self.margin_label.configure(text=f"Cut Margin: {value:.1f}s")
    
    def _load_template(self, template_name):
        """Load a prompt template."""
        templates = self.config.list_templates()
        for template in templates:
            if template['name'] == template_name:
                self.prompt_text.delete("1.0", "end")
                self.prompt_text.insert("1.0", template['prompt'])
                break
    
    def _save_template(self):
        """Save current prompt as template."""
        dialog = ctk.CTkInputDialog(
            text="Enter template name:",
            title="Save Template"
        )
        name = dialog.get_input()
        
        if name:
            prompt = self.prompt_text.get("1.0", "end-1c")
            self.config.save_template(name, f"User template: {name}", prompt)
            messagebox.showinfo("Success", f"Template '{name}' saved!")
            
            # Refresh template list
            self._refresh_template_list()
    
    def _refresh_template_list(self):
        """Refresh template combo box."""
        # This would require recreating the combo box - simplified for now
        pass
    
    def _estimate_cost(self):
        """Estimate processing cost."""
        if not self.selected_videos:
            messagebox.showwarning("Warning", "Please select videos first!")
            return
        
        backend = self.backend_var.get()
        
        try:
            if backend == "gemini":
                api_key = self.config.get_api_key('gemini') or self.api_key_var.get()
                if not api_key:
                    messagebox.showerror("Error", "Please enter Gemini API key!")
                    return
                
                model = self.gemini_model_var.get()
                analyzer = GeminiAnalyzer({'api_key': api_key, 'model': model})
            else:
                model = self.ollama_model_var.get()
                analyzer = OllamaAnalyzer({'model': model})
            
            # Get first video for estimation
            video_path = self.selected_videos[0]
            estimate = analyzer.estimate_cost(video_path)
            
            if backend == "gemini":
                cost_text = f"Estimated: ${estimate['estimated_cost_usd']:.3f} ({estimate['duration_seconds']:.0f}s video)"
                if estimate.get('warning'):
                    cost_text += f" - ⚠️ {estimate['warning']}"
            else:
                cost_text = f"Estimated: {estimate['estimated_time_minutes']:.1f} min processing time"
            
            self.cost_label.configure(text=cost_text)
            
        except Exception as e:
            messagebox.showerror("Error", f"Cost estimation failed: {e}")
    
    def _start_processing(self):
        """Start video processing."""
        if not self.selected_videos:
            messagebox.showwarning("Warning", "Please select videos first!")
            return
        
        prompt = self.prompt_text.get("1.0", "end-1c").strip()
        if not prompt:
            messagebox.showwarning("Warning", "Please enter analysis prompt!")
            return
        
        # Disable UI
        self.processing = True
        self.process_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        
        # Start processing in thread
        thread = threading.Thread(target=self._process_videos, args=(prompt,))
        thread.daemon = True
        thread.start()
    
    def _process_videos(self, prompt: str):
        """Process videos (runs in separate thread)."""
        try:
            backend = self.backend_var.get()
            margin = self.margin_var.get()
            
            # Initialize analyzer
            if backend == "gemini":
                api_key = self.config.get_api_key('gemini') or self.api_key_var.get()
                model = self.gemini_model_var.get()
                analyzer = GeminiAnalyzer({'api_key': api_key, 'model': model})
            else:
                model = self.ollama_model_var.get()
                analyzer = OllamaAnalyzer({'model': model})
            
            # Detect sequences
            sequences = self.gopro_handler.detect_sequences(self.selected_videos)
            
            for seq_idx, sequence in enumerate(sequences):
                if not self.processing:
                    break
                
                self._update_progress(f"Processing sequence {seq_idx+1}/{len(sequences)}...", 0.0)
                
                # Get sequence name
                seq_name = self.gopro_handler.get_sequence_name(sequence)
                
                # Concatenate if needed
                if len(sequence) > 1:
                    temp_dir = Path("temp_videos")
                    temp_dir.mkdir(exist_ok=True)
                    concat_path = str(temp_dir / f"{seq_name}_concat.mp4")
                    
                    video_path = self.gopro_handler.concatenate_sequence(
                        sequence,
                        concat_path,
                        lambda msg, prog: self._update_progress(msg, prog * 0.1)
                    )
                else:
                    video_path = sequence[0]
                
                # Check if compression needed
                if self.preprocessor.needs_compression(video_path) and backend == "gemini":
                    self._update_progress("Compressing video...", 0.1)
                    video_path = self.preprocessor.compress_for_analysis(
                        video_path,
                        progress_callback=lambda msg, prog: self._update_progress(msg, 0.1 + prog * 0.1)
                    )
                
                # Analyze video
                self._update_progress("Analyzing video with AI...", 0.2)
                result = analyzer.analyze_video(
                    video_path,
                    prompt,
                    progress_callback=lambda msg, prog: self._update_progress(msg, 0.2 + prog * 0.5)
                )
                
                # Extract segments
                output_dir = Path("output") / seq_name
                self._update_progress("Extracting segments...", 0.7)
                
                extraction_result = self.extractor.extract_segments(
                    video_path,
                    result.segments,
                    str(output_dir),
                    margin_seconds=margin,
                    progress_callback=lambda msg, prog: self._update_progress(msg, 0.7 + prog * 0.3)
                )
                
                # Save to history
                self.config.save_analysis_history({
                    'video': video_path,
                    'backend': backend,
                    'model': result.model_used,
                    'segments_found': len(result.segments),
                    'cost': result.estimated_cost,
                    'output_dir': str(output_dir)
                })
            
            self._update_progress("Processing complete!", 1.0)
            
            # Show success message
            self.root.after(100, lambda: messagebox.showinfo(
                "Success",
                f"Processing complete!\nSegments saved to: output/"
            ))
            
        except Exception as e:
            error_msg = str(e)
            self.root.after(100, lambda: messagebox.showerror("Error", f"Processing failed:\n{error_msg}"))
            
        finally:
            # Re-enable UI
            self.processing = False
            self.root.after(100, self._reset_ui)
    
    def _update_progress(self, message: str, progress: float):
        """Update progress bar and label."""
        self.root.after(0, lambda: self.progress_label.configure(text=message))
        self.root.after(0, lambda: self.progress_bar.set(progress))
    
    def _reset_ui(self):
        """Reset UI after processing."""
        self.process_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")
        self.progress_bar.set(0)
        self.progress_label.configure(text="Ready")
    
    def _cancel_processing(self):
        """Cancel current processing."""
        self.processing = False
        self._reset_ui()
    
    def _load_settings(self):
        """Load saved settings."""
        # Load API key
        api_key = self.config.get_api_key('gemini')
        if api_key:
            self.api_key_var.set(api_key)
        
        # Load defaults
        self.backend_var.set(self.config.get_setting('default_backend', 'gemini'))
        self.gemini_model_var.set(self.config.get_setting('default_gemini_model', 'gemini-3-flash'))
        self.ollama_model_var.set(self.config.get_setting('default_ollama_model', 'llava:13b'))
        self.margin_var.set(self.config.get_setting('default_margin_seconds', 2.0))
        
        self._on_backend_change()
        self._update_margin_label(self.margin_var.get())
    
    def _save_settings(self):
        """Save current settings."""
        self.config.set_setting('default_backend', self.backend_var.get())
        self.config.set_setting('default_gemini_model', self.gemini_model_var.get())
        self.config.set_setting('default_ollama_model', self.ollama_model_var.get())
        self.config.set_setting('default_margin_seconds', self.margin_var.get())
    
    def run(self):
        """Run the application."""
        # Save settings on close
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)
        self.root.mainloop()
    
    def _on_closing(self):
        """Handle window close."""
        self._save_settings()
        self.root.destroy()


def main():
    """Main entry point."""
    app = VideoEditorGUI()
    app.run()


if __name__ == "__main__":
    main()
