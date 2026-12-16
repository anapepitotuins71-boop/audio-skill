# audio-skill

Una herramienta de línea de comandos (y skill para Claude Code) que **entiende el audio de videos, archivos y micrófono** y se lo cuenta por texto a una IA.

Muchos modelos, como Claude, no aceptan audio. Esta herramienta hace de "oídos": transcribe la voz, analiza la música y, si quieres, pide a un modelo con audio nativo que describa lo que suena. Luego pasa todo como texto a la IA que elijas para que responda tus preguntas.

## Qué hace

1. **Transcribe** la voz con Whisper (local y gratis).
2. **Analiza la música** con librosa: tempo (BPM), tonalidad estimada, energía por tramos, brillo del timbre y cuánta voz hay frente a música.
3. **Escucha** (opcional, `--listen`): un modelo con audio nativo (Gemini u OpenAI) describe género, instrumentos, ánimo y estructura. Sin claves, un modelo local etiqueta los sonidos (instrumentos, géneros, voz).
4. **Identifica la canción** (opcional, `--identify`): reconoce el tema por huella de audio con AudD, aunque el trozo sea corto y no tenga letra.
5. **Responde** con Gemini, Groq, OpenAI, Claude u Ollama, y puedes seguir preguntando con `--chat`.
6. **Respaldo automático**: si una API falla o se agota la cuota, pasa a la siguiente. Primero las gratuitas y, si las configuras, una de pago al final.

## Instalación

```bash
git clone https://github.com/anapepitotuins71-boop/audio-skill.git
cd audio-skill
pip install -r requirements.txt
sudo apt install ffmpeg      # macOS: brew install ffmpeg
```

## Primer uso: configurar las APIs

```bash
python audio_skill.py --setup
```

El asistente te pide, por orden, una API principal gratuita (Gemini), un respaldo gratuito (Groq) y, opcionalmente, uno de pago (OpenAI o Claude). Si no tienes la clave, te da el enlace y los pasos para crearla. Las claves se guardan solo en tu equipo (`~/.config/audio_skill/config.json`, permisos 600).

También funciona sin APIs: Whisper, `--listener local` y Ollama corren en tu equipo.

## Uso

```bash
# Transcribir un video
python audio_skill.py --file video.mp4 --transcribe-only

# Escuchar una canción o un video y resumirlo
python audio_skill.py --file cancion.mp3 --listen

# Hacer una pregunta concreta
python audio_skill.py --file video.mp4 --listen --ask "¿Qué instrumentos suenan y qué ánimo transmite?"

# Conversar sobre el audio (línea vacía para salir)
python audio_skill.py --file video.mp4 --listen --chat

# Saber qué canción es (huella de audio, necesita token de AudD)
python audio_skill.py --file clip.mp3 --identify-only

# Conversar sobre el audio con la canción ya identificada
python audio_skill.py --file clip.mp3 --listen --identify --chat

# Grabar 30 segundos del micrófono
python audio_skill.py --mic --duration 30 --listen
```

Más opciones (`--provider`, `--listener`, `--max-seconds`, `--system`, modelos y alternativas gratuitas) en [SKILL.md](SKILL.md).

## Ejemplo real

Probado con un video de música clásica (Beethoven, Trío n.º 1 en Sol mayor, Chicago Chamber Music Workshop, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Chicago_Chamber_Music_Workshop_Final_Concert_-_Beethoven_Trio_No_1_in_G.webm), CC BY 3.0), sin claves de API y con `--listen --listener local`:

```
Tonalidad estimada: Sol mayor (aproximada)
Brillo (centroide espectral): 1360 Hz, timbre oscuro/grave
Voz según Whisper: 0 s (0%); el resto (100%) es música, ambiente o silencio
Sonidos detectados: Violin, fiddle (22%), Cello (22%), Music (18%), Bowed string instrument (16%), ...
```

Acertó la tonalidad del título y detectó violín y violonchelo sin voz. El tempo salió como 170 BPM, una estimación que puede ser el doble del real. Con una clave de Gemini, `--listen` añade además una descripción redactada del género, el ánimo y la estructura.

## Limitaciones

- Claude no oye audio directamente: "oye" a través de la transcripción, el análisis y la descripción de otro modelo.
- Reconocer canciones (`--identify`) usa AudD, que ofrece una prueba gratis limitada (unas 300 consultas) y después es de pago. No he podido probarlo con un token real. Sin él, la skill no identifica canciones: Whisper falla con rap y músicas con mucho ritmo (en una prueba con 15 s de una canción de rap devolvió una o dos palabras).
- El idioma por defecto es español; usa `--language auto` o `--language en` para otros.
- Tempo y tonalidad son estimaciones.
- Con `--listen` solo se analizan los primeros 300 segundos (`--max-seconds`).
- Si usas el nivel gratuito de una API, el proveedor puede usar tus datos; revisa sus condiciones.

## Pruebas

```bash
pip install numpy soundfile librosa openai
python tests/test_skill.py
```

Simulan Whisper y las APIs: no necesitan claves ni descargan modelos.

## Licencia

[MIT](LICENSE)
