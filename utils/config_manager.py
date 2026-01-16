"""Configuration and template management."""

import os
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv, set_key


class ConfigManager:
    """Manage application configuration and templates."""
    
    def __init__(self, config_dir: str = "."):
        """Initialize configuration manager."""
        self.config_dir = Path(config_dir)
        self.templates_dir = self.config_dir / "templates"
        self.templates_dir.mkdir(exist_ok=True)
        
        self.settings_file = self.config_dir / "settings.json"
        self.history_file = self.config_dir / "history.json"
        self.env_file = self.config_dir / ".env"
        
        # Load environment variables
        load_dotenv(self.env_file)
        
        # Load or create default settings
        self.settings = self._load_settings()
    
    def _load_settings(self) -> Dict[str, Any]:
        """Load settings from file or create defaults."""
        if self.settings_file.exists():
            with open(self.settings_file, 'r') as f:
                return json.load(f)
        else:
            # Default settings
            return {
                'default_backend': 'gemini',
                'default_gemini_model': 'gemini-3-flash',
                'default_ollama_model': 'llava:13b',
                'default_margin_seconds': 2.0,
                'default_frame_rate': 1.0,
                'preserve_quality': True,
                'window_geometry': None,
                'last_video_directory': None
            }
    
    def save_settings(self):
        """Save settings to file."""
        with open(self.settings_file, 'w') as f:
            json.dump(self.settings, f, indent=2)
    
    def get_setting(self, key: str, default: Any = None) -> Any:
        """Get a setting value."""
        return self.settings.get(key, default)
    
    def set_setting(self, key: str, value: Any):
        """Set a setting value."""
        self.settings[key] = value
        self.save_settings()
    
    def get_api_key(self, service: str = 'gemini') -> Optional[str]:
        """Get API key from environment."""
        if service == 'gemini':
            return os.getenv('GEMINI_API_KEY')
        return None
    
    def set_api_key(self, key: str, service: str = 'gemini'):
        """Set API key in .env file."""
        if not self.env_file.exists():
            self.env_file.touch()
        
        if service == 'gemini':
            set_key(str(self.env_file), 'GEMINI_API_KEY', key)
        
        # Reload environment
        load_dotenv(self.env_file, override=True)
    
    # Template management
    
    def save_template(self, name: str, description: str, prompt: str) -> str:
        """Save a prompt template."""
        template_data = {
            'name': name,
            'description': description,
            'prompt': prompt
        }
        
        # Sanitize filename
        safe_name = "".join(c for c in name if c.isalnum() or c in (' ', '-', '_')).strip()
        template_file = self.templates_dir / f"{safe_name}.json"
        
        with open(template_file, 'w', encoding='utf-8') as f:
            json.dump(template_data, f, indent=2, ensure_ascii=False)
        
        return str(template_file)
    
    def load_template(self, template_file: str) -> Dict[str, str]:
        """Load a template from file."""
        with open(template_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def list_templates(self) -> List[Dict[str, str]]:
        """List all available templates."""
        templates = []
        
        for template_file in self.templates_dir.glob("*.json"):
            try:
                template_data = self.load_template(str(template_file))
                template_data['file'] = str(template_file)
                templates.append(template_data)
            except:
                pass
        
        return templates
    
    def delete_template(self, template_file: str):
        """Delete a template file."""
        Path(template_file).unlink()
    
    # Analysis history
    
    def save_analysis_history(self, entry: Dict[str, Any]):
        """Save an analysis to history."""
        history = self._load_history()
        
        # Add timestamp
        from datetime import datetime
        entry['timestamp'] = datetime.now().isoformat()
        
        history.append(entry)
        
        # Keep last 100 entries
        history = history[-100:]
        
        with open(self.history_file, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
    
    def _load_history(self) -> List[Dict[str, Any]]:
        """Load analysis history."""
        if self.history_file.exists():
            with open(self.history_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []
    
    def get_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent analysis history."""
        history = self._load_history()
        return history[-limit:]
    
    def export_config(self, export_path: str):
        """Export configuration to file."""
        export_data = {
            'settings': self.settings,
            'templates': self.list_templates()
        }
        
        with open(export_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
    
    def import_config(self, import_path: str):
        """Import configuration from file."""
        with open(import_path, 'r', encoding='utf-8') as f:
            import_data = json.load(f)
        
        # Import settings
        if 'settings' in import_data:
            self.settings.update(import_data['settings'])
            self.save_settings()
        
        # Import templates
        if 'templates' in import_data:
            for template in import_data['templates']:
                self.save_template(
                    template['name'],
                    template['description'],
                    template['prompt']
                )
    
    # Create default templates
    
    def create_default_templates(self):
        """Create default prompt templates."""
        default_templates = [
            {
                'name': 'ASMR Focus',
                'description': 'Optimized for ASMR model building videos',
                'prompt': '''Analyze this ASMR model car assembly video. Identify segments with:
- Interesting mechanical sounds and clear audio
- Smooth, precise movements
- Good lighting and close-up details
- Clear verbal explanations (if any)

Avoid segments with:
- Long silences or background noise
- Shaky camera or poor focus
- Repetitive or uninteresting actions

Focus on creating a compelling 3-5 minute final video that showcases the beauty and precision of model building.'''
            },
            {
                'name': 'Action Highlights',
                'description': 'Find the most dynamic and visually interesting moments',
                'prompt': '''Find the most dynamic and visually interesting moments in this video. Focus on:
- Precise assembly actions
- Detailed close-ups
- Satisfying mechanical movements
- Key steps in the building process

Select segments that would create an engaging highlights reel.'''
            },
            {
                'name': 'Tutorial Edit',
                'description': 'Educational content with clear instructions',
                'prompt': '''Select segments that clearly show the assembly process for educational purposes:
- Steps with clear visual demonstration
- Good audio explanation
- Proper lighting to see details
- Logical sequence of assembly steps

Create a coherent tutorial flow from start to finish.'''
            }
        ]
        
        for template in default_templates:
            try:
                self.save_template(
                    template['name'],
                    template['description'],
                    template['prompt']
                )
            except:
                pass  # Template might already exist
