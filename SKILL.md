# Skill de Audio para Claude Code y OpenAI

Extrae audio de video o graba desde el micrófono, lo transcribe con Whisper
y envía el texto a modelos de OpenAI, Anthropic (Claude) o Google (Gemini).
Con `--listen` además "escucha" el audio (música, ambiente, voz) y se lo
cuenta por texto a modelos que no aceptan audio nativo, como Claude.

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
python audio_skill.py --file video.mp4 --provider claude
```

Solo transcribir (sin enviar a IA):

```bash
python audio_skill.py --file video.mp4 --transcribe-only
```

Grabar micrófono en tiempo real:

```bash
python audio_skill.py --mic --provider openai
```

Grabar por tiempo limitado:

```bash
python audio_skill.py --mic --duration 30 --provider gemini
```

Con prompt del sistema:

```bash
python audio_skill.py --file video.mp4 --provider claude --system "Eres un asistente que analiza contenido de audio y video. Resume lo dicho."
```

Con API key por argumento:

```bash
python audio_skill.py --file video.mp4 --provider openai --api-key sk-...
```

Si no pasas `--model`, se usa el modelo por defecto de cada proveedor.

## Escuchar música y audio

Whisper solo transcribe voz. Con `--listen` el audio pasa por tres pasos y
todo llega a la IA como texto:

1. **Transcripción** con Whisper.
2. **Análisis local** con librosa: duración, tempo (BPM), tonalidad estimada,
   energía por tramos, brillo del timbre y proporción de voz frente a música/ambiente.
3. **Oído nativo**: un modelo con audio nativo (Gemini u OpenAI) escucha el audio
   y describe género, instrumentos, voz, ánimo, estructura y sonidos de fondo.

Escuchar un audio o video con Claude:

```bash
python audio_skill.py --file cancion.mp3 --provider claude --listen
```

Hacer una pregunta concreta:

```bash
python audio_skill.py --file cancion.mp3 --provider claude --listen --ask "¿Qué instrumentos suenan y qué ánimo transmite?"
```

Conversar sobre el audio (línea vacía o Ctrl+D para salir):

```bash
python audio_skill.py --file cancion.mp3 --provider claude --listen --chat
```

Elegir qué modelo escucha (por defecto Gemini si hay `GEMINI_API_KEY`, si no OpenAI):

```bash
python audio_skill.py --file cancion.mp3 --provider claude --listen --listener openai
```

Limitar los segundos analizados (por defecto 300):

```bash
python audio_skill.py --file cancion.mp3 --provider claude --listen --max-seconds 120
```

Con `--mic` funciona igual:

```bash
python audio_skill.py --mic --duration 20 --provider claude --listen --chat
```

Si `--provider` es `gemini` o `openai` y no pasas `--ask`, `--chat` ni `--system`,
la respuesta es directamente la descripción del propio modelo.

## Cómo funciona

1. **Entrada**: archivo de video/audio o micrófono en tiempo real.
2. **Conversión**: ffmpeg lo pasa a un WAV mono temporal, que se borra al terminar. El archivo original no se toca.
3. **Transcripción**: openai-whisper convierte el audio a texto (español por defecto).
4. **Escucha** (solo con `--listen`): informe de librosa y descripción del modelo con audio nativo.
5. **Envío a IA**: el texto (más el informe y la descripción) se envía a OpenAI, Claude o Gemini.
6. **Salida**: se muestran la transcripción, el análisis y la respuesta.

## Modelos por defecto

| Proveedor | Modelo | Audio nativo | Uso |
|-----------|--------|--------------|-----|
| OpenAI | gpt-4o-mini | No (texto) | Respuestas rápidas y baratas |
| OpenAI | gpt-4o-audio-preview | Sí | Solo como oyente con `--listen` |
| Anthropic | claude-haiku-5-5 | No | Razona sobre el texto del audio |
| Google | gemini-2.5-flash | Sí | Respuestas y oyente con `--listen` |

## Limitaciones

- Claude no oye el audio directamente: "oye" a través de la transcripción, el informe de librosa y la descripción de otro modelo. Si ese modelo se equivoca, Claude también.
- El reconocimiento de canciones por la melodía no es fiable; sin letra audible, un título acertado es casi siempre casualidad.
- Whisper puede inventar texto en tramos de música sin voz.
- Con `--listen` solo se analizan los primeros `--max-seconds` segundos.
- Tempo y tonalidad son estimaciones y pueden fallar (por ejemplo, el doble o la mitad del tempo real).
