# Skill de Audio para Claude Code y OpenAI

Extrae audio de video o graba desde el micrófono, lo transcribe con Whisper
y envía el texto a modelos de OpenAI, Anthropic (Claude) o Google (Gemini).
Sirve para que modelos que no aceptan audio nativo (como Claude) entiendan
videos con voz, música o audio de micrófono en tiempo real.

## Instalación

```bash
pip install -r requirements.txt
```

Necesitas ffmpeg en el sistema:

```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg
```

## Variables de entorno

```bash
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export GEMINI_API_KEY="AIza..."
```

## Uso

Procesar un video (extrae el audio automáticamente):

```bash
python audio_skill.py --file video.mp4 --provider claude --model claude-3-haiku-20240307
```

Solo transcribir (sin enviar a IA):

```bash
python audio_skill.py --file video.mp4 --transcribe-only
```

Grabar micrófono en tiempo real:

```bash
python audio_skill.py --mic --provider openai --model gpt-4o-mini
```

Grabar por tiempo limitado:

```bash
python audio_skill.py --mic --duration 30 --provider gemini --model gemini-1.5-flash
```

Con prompt del sistema:

```bash
python audio_skill.py --file video.mp4 --provider claude --system "Eres un asistente que analiza contenido de audio y video. Resume lo dicho y detecta si hay música de fondo."
```

Con API key por argumento:

```bash
python audio_skill.py --file video.mp4 --provider openai --api-key sk-...
```

## Cómo funciona

1. **Entrada**: archivo de video/audio o micrófono en tiempo real.
2. **Extracción**: si es video, extrae la pista de audio a WAV con ffmpeg.
3. **Transcripción**: openai-whisper convierte el audio a texto (idioma español por defecto).
4. **Envío a IA**: el texto se envía a OpenAI, Claude o Gemini según el proveedor elegido.
5. **Salida**: se muestra la transcripción y la respuesta de la IA.

## Modelos recomendados

| Proveedor | Modelo | Audio nativo | Uso |
|-----------|--------|--------------|-----|
| OpenAI | gpt-4o-mini | Sí | Rápido y barato |
| Anthropic | claude-3-haiku | No | Transcripción + texto |
| Google | gemini-1.5-flash | Sí | Audio/video nativo |

## Limitaciones

- Whisper transcribe voz hablada; la música instrumental no se convierte en texto, pero se detecta como audio/no-speech.
- Para que Claude entienda música, usa un `--system` que le pida analizar la transcripción y mencionar si hay música de fondo.
