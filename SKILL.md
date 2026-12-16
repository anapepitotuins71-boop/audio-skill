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
export GROQ_API_KEY="gsk_..."
```

## Configurar las APIs (primera vez)

La primera vez que lo ejecutas sin ninguna API configurada, el asistente se abre solo.
También puedes lanzarlo cuando quieras:

```bash
python audio_skill.py --setup
```

Te pregunta, por orden:

1. **API principal (gratis): Gemini.** "¿Tienes una API key?" Si respondes que no, te da el enlace, los pasos para crear la cuenta y la clave, y puede abrir el enlace en tu navegador. Después pegas la clave (no se ve al pegarla).
2. **Respaldo gratis: Groq.** Lo mismo, por si la principal se agota.
3. **Respaldo de pago (opcional): OpenAI o Claude.** Lo mismo. Solo se usa si las gratuitas fallan y puede costar dinero.

Puedes saltar cualquier paso con Enter. Las claves se guardan solo en tu equipo, en
`~/.config/audio_skill/config.json` (permisos 600), nunca en el repositorio. También funcionan las
variables de entorno y `--api-key`.

Con el `--provider auto` por defecto, el script usa las APIs en ese orden y, si una falla o se
agota la cuota, pasa a la siguiente automáticamente (avisa cuando entra una de pago). El oyente de
`--listen` sigue la misma lógica: Gemini, luego OpenAI si lo configuraste, y por último el local
gratuito. Groq no oye audio, así que como respaldo solo responde sobre el texto. Si indicas
`--provider` o `--listener` concretos, usa solo ese.

## Opciones gratuitas

Whisper ya es gratis y corre en tu equipo. Para no pagar nada más:

**APIs con nivel gratuito (sin tarjeta, con límites de uso):**

- **Gemini (recomendado)**: crea una clave en [Google AI Studio](https://aistudio.google.com/apikey) sin activar facturación. Entiende audio de forma nativa, así que con una sola clave gratis funciona todo `--listen`. Los límites cambian: consúltalos en AI Studio. En el nivel gratuito, Google puede usar tus datos para mejorar sus productos.
- **Groq** (`--provider groq`, variable `GROQ_API_KEY`): modelos de lenguaje de texto con nivel gratuito. No oye audio; sirve para responder sobre la transcripción y el informe. Los límites y los modelos disponibles cambian: si el modelo por defecto ya no existe, usa `--model`.

**Local, sin API ni conexión:**

- **`--provider ollama`**: un modelo de lenguaje local con [Ollama](https://ollama.com).
- **`--listener local`**: etiquetado de sonidos local (modelo AST entrenado con AudioSet). La primera vez descarga unos 350 MB.

Todo gratis con una sola clave:

```bash
export GEMINI_API_KEY="AIza..."
python audio_skill.py --file cancion.mp3 --provider gemini --listen --chat
```

Gratis con Groq respondiendo y Gemini escuchando:

```bash
export GROQ_API_KEY="gsk_..."
export GEMINI_API_KEY="AIza..."
python audio_skill.py --file cancion.mp3 --provider groq --listen --chat
```

Todo gratis y sin conexión (tras las descargas):

```bash
ollama pull llama3.2
python audio_skill.py --file cancion.mp3 --provider ollama --listen --listener local --chat
```

OpenAI y Anthropic (Claude) son de pago: no hay API gratuita de Claude.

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
3. **Oído**: un modelo con audio nativo (Gemini u OpenAI) escucha el audio
   y describe género, instrumentos, voz, ánimo, estructura y sonidos de fondo.
   Alternativa gratuita: `--listener local` da etiquetas de sonido (por ejemplo
   "Pop music", "Guitar", "Singing") en lugar de una descripción redactada.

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

Elegir quién escucha (por defecto Gemini u OpenAI si hay clave; si no, `local`, que es gratis):

```bash
python audio_skill.py --file cancion.mp3 --provider claude --listen --listener openai
```

Idioma del audio (por defecto español; usa `auto` para detectarlo o `en`, `fr`... para otro):

```bash
python audio_skill.py --file song.mp3 --listen --language auto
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

## Identificar canciones

Whisper solo transcribe voz: no sabe qué canción suena. Para eso existe `--identify`, que
reconoce el tema por huella de audio con [AudD](https://audd.io), incluso con trozos cortos
y sin letra:

```bash
python audio_skill.py --file clip.mp3 --identify-only
```

Con `--identify` (sin `-only`) el resultado se suma al contexto, y la IA puede hablar de la
canción con `--ask` o `--chat`. Se envían a AudD unos 20 segundos del centro del audio.

El token se configura con `--setup` (paso opcional), con la variable `AUDD_API_TOKEN` o con
`--audd-token`. AudD ofrece una prueba gratis limitada (unas 300 consultas) y después es de
pago: esta es la única función que puede costar dinero si superas la prueba y contratas un plan.
AcoustID, otra opción gratuita, no sirve para trozos cortos.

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
| Google | gemini-2.5-flash | Sí | Respuestas y oyente con `--listen` (hay nivel gratuito con límites) |
| Groq | llama-3.1-8b-instant | No | Nivel gratuito, solo texto |
| Ollama (local) | llama3.2 | No | Gratis, sin conexión. Otro modelo: `--model` |
| Local (AST) | MIT/ast-finetuned-audioset-10-10-0.4593 | Etiquetas | Gratis, solo como `--listener local` |

## Limitaciones

- Claude no oye el audio directamente: "oye" a través de la transcripción, el informe de librosa y la descripción de otro modelo. Si ese modelo se equivoca, Claude también.
- El reconocimiento de canciones por la melodía no es fiable; sin letra audible, un título acertado es casi siempre casualidad.
- `--listener local` solo da etiquetas de sonido (en inglés), no una descripción ni la letra: es menos rico que Gemini u OpenAI.
- Whisper falla con rap o canciones con mucho ritmo y base instrumental: puede devolver una o dos palabras en vez de la letra. Sin letra fiable, la skill no puede decir qué canción es.
- Whisper puede inventar texto en tramos de música sin voz.
- Con `--listen` solo se analizan los primeros `--max-seconds` segundos.
- Tempo y tonalidad son estimaciones y pueden fallar (por ejemplo, el doble o la mitad del tempo real).
