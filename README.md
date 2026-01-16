# AI Video Editor for ASMR Content

Applicazione Python che usa Gemini 3 o Ollama per analizzare video ASMR di montaggio modellini e generare automaticamente segmenti video ottimizzati.

## Features

- ✅ Analisi video con Gemini 3 (Flash/Pro) o Ollama (locale)
- ✅ Gestione automatica sequenze GoPro multi-file
- ✅ Compressione intelligente video >2GB
- ✅ Estrazione segmenti con preservazione qualità 2K
- ✅ GPU acceleration (NVIDIA/AMD/Intel)
- ✅ Timeline JSON + script FFmpeg eseguibili
- ✅ Template prompt salvabili
- ✅ Stima costi token real-time

## Prerequisiti

1. **Python 3.9+**
2. **FFmpeg** installato e disponibile nel PATH
   - Windows: Download da https://ffmpeg.org/download.html
   - Aggiungi ffmpeg.exe al PATH di sistema

3. **GPU (opzionale ma consigliato)**
   - NVIDIA: Driver CUDA per h264_nvenc
   - AMD: Driver per h264_amf
   - Intel: Quick Sync per h264_qsv

## Installazione

```bash
# Clone o scarica il progetto
cd AI_Video_editor

# Crea ambiente virtuale
python -m venv venv

# Attiva ambiente
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Installa dipendenze
pip install -r requirements.txt

# Copia e configura .env
copy .env.example .env
# Modifica .env con la tua API key Gemini
```

## Configurazione

1. Ottieni API key Gemini da: https://aistudio.google.com/app/apikey
2. Inserisci la key nel file `.env`:
   ```
   GEMINI_API_KEY=tua_api_key_qui
   ```

3. (Opzionale) Per Ollama locale:
   ```bash
   # Installa Ollama
   # Scarica modello vision
   ollama pull llava:13b
   ```

## Uso

```bash
python main.py
```

### Workflow

1. Seleziona backend (Gemini o Ollama)
2. Scegli modello
3. Carica video sorgente (supporta multi-selezione GoPro)
4. Inserisci prompt (es: "ASMR model car assembly, focus on interesting sounds")
5. Imposta margine taglio (0-5 secondi)
6. Click "Analizza e Taglia Video"
7. Trova segmenti estratti in `output/[nome_video]/`

## Struttura Output

```
output/
  └── GOPR0123/
      ├── segment_001.mp4
      ├── segment_002.mp4
      ├── segment_003.mp4
      ├── timeline.json
      ├── cut_script.bat
      └── analysis_log.txt
```

## Template Prompt

Esempi di prompt efficaci:

- **ASMR Focus**: "Analizza questo video ASMR di montaggio modellini. Identifica segmenti con suoni interessanti, movimenti fluidi e spiegazioni chiare. Evita silenzi lunghi."

- **Action Highlights**: "Trova i momenti più dinamici e visivamente interessanti, focalizzandoti su azioni precise e dettagli del modellino."

- **Tutorial Edit**: "Seleziona segmenti che mostrano chiaramente i passaggi di montaggio con buona illuminazione e audio pulito."

## Costi Stimati (Gemini 3)

- **Gemini 3 Flash**: ~$0.20 per 10 minuti di video
- **Gemini 3 Pro**: ~$3.00 per 10 minuti di video

L'applicazione mostra stima PRIMA dell'elaborazione.

## Troubleshooting

**FFmpeg non trovato**: Verifica che ffmpeg sia nel PATH
```bash
ffmpeg -version
```

**GPU non rilevata**: L'app usa automaticamente CPU encoding
