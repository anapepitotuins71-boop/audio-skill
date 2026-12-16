#!/usr/bin/env python3
"""
Skill de audio para Claude Code y OpenAI.
Extrae audio de video o graba micrófono, lo transcribe con Whisper
y envía el texto a OpenAI, Anthropic (Claude) o Gemini.

Con --listen además "escucha" el audio: análisis local con librosa
y una descripción de un modelo con audio nativo (Gemini u OpenAI),
todo convertido a texto para que Claude pueda razonar sobre música,
ambiente y voz.
"""

import argparse
import base64
import getpass
import json
import os
import subprocess
import sys
import tempfile
import time
import webbrowser
from pathlib import Path

SAMPLE_RATE = 16000

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "claude": "claude-haiku-5-5",
    "gemini": "gemini-2.5-flash",
    "ollama": "llama3.2",
    "groq": "llama-3.1-8b-instant",
}
# None = no necesita clave (opciones locales y gratuitas)
ENV_KEYS = {
    "openai": "OPENAI_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "audd": "AUDD_API_TOKEN",  # solo para --identify, no es un proveedor de chat
    "ollama": None,
    "local": None,
}
LISTEN_MODELS = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-audio-preview",
}
CONFIG_PATH = Path(os.getenv("AUDIO_SKILL_CONFIG") or Path.home() / ".config" / "audio_skill" / "config.json")
PAID = {"openai", "claude"}
DEFAULT_ORDER = ["gemini", "groq", "openai", "claude"]  # gratis primero, de pago al final
KEY_INFO = {
    "gemini": ("Gemini (Google)", "https://aistudio.google.com/apikey",
               "Inicia sesión con tu cuenta de Google (o crea una) y pulsa «Create API key»."),
    "groq": ("Groq", "https://console.groq.com/keys",
             "Crea una cuenta con tu email o Google y pulsa «Create API Key»."),
    "openai": ("OpenAI", "https://platform.openai.com/api-keys",
               "Crea una cuenta, añade saldo en Billing y pulsa «Create new secret key»."),
    "claude": ("Anthropic (Claude)", "https://console.anthropic.com/settings/keys",
               "Crea una cuenta, añade saldo en Billing y pulsa «Create Key»."),
    "audd": ("AudD (identificar canciones)", "https://audd.io",
             "Regístrate y copia tu API token desde tu panel."),
}
AUDD_URL = "https://api.audd.io/"
IDENTIFY_SECONDS = 20
LOCAL_LISTEN_MODEL ="MIT/ast-finetuned-audioset-10-10-0.4593"
OLLAMA_URL = "http://localhost:11434/v1"
GROQ_URL = "https://api.groq.com/openai/v1"

LISTEN_PROMPT = (
    "Escucha el audio y descríbelo en español con el mayor detalle posible: "
    "género musical, instrumentos, voz y letra (si la hay), estado de ánimo, "
    "estructura (intro, estrofas, estribillo, final), ritmo y sonidos de fondo. "
    "Si es una canción conocida y la reconoces con seguridad, dilo; si no, no inventes."
)
LISTEN_SYSTEM = (
    "Recibes información de un audio que no puedes oír directamente: una transcripción, "
    "un análisis técnico y la descripción de un modelo que sí escuchó el audio. "
    "Responde basándote solo en eso y di cuando algo no se pueda saber."
)

NOTES = ["Do", "Do#", "Re", "Re#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si"]
KEY_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KEY_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]


def check_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except Exception:
        print("Error: ffmpeg no está instalado. Instálalo con: sudo apt install ffmpeg")
        sys.exit(1)


def to_wav(path, max_seconds=None):
    """Convierte audio o video a un WAV mono temporal. El llamador lo borra."""
    fd, wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    cmd = [
        "ffmpeg", "-y", "-i", str(path),
        "-vn", "-acodec", "pcm_s16le",
        "-ar", str(SAMPLE_RATE), "-ac", "1",
    ]
    if max_seconds:
        cmd += ["-t", str(max_seconds)]
    cmd.append(wav)
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        os.unlink(wav)
        print(f"Error de ffmpeg al leer {path}:\n{e.stderr.decode(errors='replace')[-500:]}")
        sys.exit(1)
    return wav


def load_whisper(model_name="base"):
    import whisper
    print(f"Cargando Whisper ({model_name})...")
    return whisper.load_model(model_name)


def transcribe(model, audio_path, language="es"):
    result = model.transcribe(audio_path, language=None if language == "auto" else language)
    return result.get("text", ""), result.get("language", "es"), result.get("segments", [])


def record_microphone(duration=None):
    import numpy as np
    import sounddevice as sd

    print("Grabando... (Ctrl+C para detener)")
    frames = []
    recording = True

    def callback(indata, frame_count, time_info, status):
        if status:
            print(status, file=sys.stderr)
        if recording:
            frames.append(indata.copy())

    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, callback=callback):
            if duration:
                time.sleep(duration)
            else:
                while True:
                    time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nGrabación detenida.")

    recording = False
    if not frames:
        return None
    return np.concatenate(frames, axis=0).flatten()


def save_array(audio_array, max_seconds=None):
    import soundfile as sf
    if max_seconds:
        audio_array = audio_array[: int(max_seconds * SAMPLE_RATE)]
    fd, wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sf.write(wav, audio_array, SAMPLE_RATE)
    return wav


def fmt_time(seconds):
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def analyze_audio(wav_path, segments):
    """Informe de texto con librosa: duración, tempo, tonalidad, energía, brillo y voz."""
    import librosa
    import numpy as np

    y, sr = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
    if len(y) == 0:
        return "El audio está vacío."
    duration = len(y) / sr
    lines = [f"Duración analizada: {fmt_time(duration)} ({duration:.1f} s)"]
    if float(np.abs(y).max()) < 1e-3:
        lines.append("El audio es silencio (volumen casi nulo): no hay música ni voz que analizar.")
        return "\n".join(lines)

    tempo = librosa.beat.beat_track(y=y, sr=sr)[0]
    lines.append(f"Tempo estimado: {float(np.atleast_1d(tempo)[0]):.0f} BPM")

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    best = None
    for mode, profile in (("mayor", KEY_MAJOR), ("menor", KEY_MINOR)):
        for i in range(12):
            score = np.corrcoef(chroma, np.roll(profile, i))[0, 1]
            if best is None or score > best[0]:
                best = (score, f"{NOTES[i]} {mode}")
    lines.append(f"Tonalidad estimada: {best[1]} (aproximada)")

    rms = librosa.feature.rms(y=y)[0]
    parts = max(1, min(8, int(duration // 5)))
    lines.append("Energía por tramos:")
    for i, chunk in enumerate(np.array_split(rms, parts)):
        db = 20 * np.log10(float(chunk.mean()) + 1e-9)
        lines.append(f"  {fmt_time(i * duration / parts)}: {db:.0f} dB")

    centroid = float(librosa.feature.spectral_centroid(y=y, sr=sr).mean())
    tone = "oscuro/grave" if centroid < 1500 else "equilibrado" if centroid < 3000 else "brillante/agudo"
    lines.append(f"Brillo (centroide espectral): {centroid:.0f} Hz, timbre {tone}")

    speech = sum(max(0.0, s["end"] - s["start"]) for s in segments if s.get("no_speech_prob", 0) < 0.6)
    ratio = min(1.0, speech / duration)
    lines.append(
        f"Voz según Whisper: {speech:.0f} s ({ratio:.0%}); "
        f"el resto ({1 - ratio:.0%}) es música, ambiente o silencio"
    )
    return "\n".join(lines)


def excerpt_wav(wav_path, seconds=IDENTIFY_SECONDS):
    """Tramo central del WAV para identificar. Devuelve (ruta, es_temporal)."""
    import soundfile as sf
    data, sr = sf.read(wav_path)
    n = int(seconds * sr)
    if len(data) <= n:
        return wav_path, False
    start = (len(data) - n) // 2
    fd, out = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sf.write(out, data[start:start + n], sr)
    return out, True


def identify_song(token, wav_path):
    """Reconoce la canción por huella de audio con AudD. Devuelve un dict o None."""
    import urllib.request
    import uuid

    path, temp = excerpt_wav(wav_path)
    try:
        boundary = uuid.uuid4().hex
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="api_token"\r\n\r\n{token}\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
                "Content-Type: audio/wav\r\n\r\n").encode()
        body += Path(path).read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(AUDD_URL, data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        resp = json.load(urllib.request.urlopen(req, timeout=60))
    finally:
        if temp:
            os.unlink(path)
    if resp.get("status") != "success":
        raise RuntimeError((resp.get("error") or {}).get("error_message", "respuesta inesperada de AudD"))
    return resp.get("result")


def describe_song(song):
    line = f"{song.get('artist', '?')} - {song.get('title', '?')}"
    extra = ", ".join(str(song[k]) for k in ("album", "release_date") if song.get(k))
    if extra:
        line += f" ({extra})"
    return line + (f"\n{song['song_link']}" if song.get("song_link") else "")


def listen_gemini(api_key, wav_path, prompt):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key)
    audio = types.Part.from_bytes(data=Path(wav_path).read_bytes(), mime_type="audio/wav")
    resp = client.models.generate_content(model=LISTEN_MODELS["gemini"], contents=[prompt, audio])
    return resp.text


def listen_openai(api_key, wav_path, prompt):
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    data = base64.b64encode(Path(wav_path).read_bytes()).decode()
    resp = client.chat.completions.create(
        model=LISTEN_MODELS["openai"],
        modalities=["text"],
        messages=[{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}},
        ]}],
    )
    return resp.choices[0].message.content


def listen_local(api_key, wav_path, prompt):
    """Etiquetado de sonidos gratis y sin conexión (AST entrenado con AudioSet)."""
    import librosa
    from transformers import pipeline

    y, sr = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
    if len(y) == 0:
        return "El audio está vacío."
    print("Cargando modelo de etiquetas de audio (la primera vez descarga unos 350 MB)...")
    clf = pipeline("audio-classification", model=LOCAL_LISTEN_MODEL)

    win = 10 * sr
    chunks = [y[i:i + win] for i in range(0, len(y), win) if len(y[i:i + win]) >= sr] or [y]
    totals, timeline = {}, []
    for n, chunk in enumerate(chunks):
        res = clf({"raw": chunk, "sampling_rate": sr}, top_k=10)
        timeline.append(f"  {fmt_time(n * 10)}: " + ", ".join(f"{r['label']} ({r['score']:.0%})" for r in res[:3]))
        for r in res:
            totals[r["label"]] = totals.get(r["label"], 0) + r["score"] / len(chunks)
    top = sorted(totals.items(), key=lambda item: -item[1])[:10]
    return (
        "Sonidos detectados (modelo AudioSet, etiquetas en inglés, promedio de todo el audio):\n  "
        + ", ".join(f"{label} ({score:.0%})" for label, score in top)
        + "\nPor tramos de 10 s:\n" + "\n".join(timeline)
    )


LISTENERS = {"gemini": listen_gemini, "openai": listen_openai, "local": listen_local}


def send_openai(api_key, text, model="gpt-4o-mini", system=None, base_url=None):
    from openai import OpenAI
    client = OpenAI(api_key=api_key, base_url=base_url)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": text})
    resp = client.chat.completions.create(model=model, messages=messages)
    return resp.choices[0].message.content


def send_claude(api_key, text, model="claude-haiku-5-5", system=None):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    kwargs = {"model": model, "max_tokens": 2048, "messages": [{"role": "user", "content": text}]}
    if system:
        kwargs["system"] = system
    resp = client.messages.create(**kwargs)
    return resp.content[0].text


def send_gemini(api_key, text, model="gemini-2.5-flash", system=None):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(system_instruction=system) if system else None
    return client.models.generate_content(model=model, contents=text, config=config).text


def send_ollama(api_key, text, model="llama3.2", system=None):
    """Modelos locales y gratis con Ollama (API compatible con OpenAI)."""
    import openai
    try:
        return send_openai("ollama", text, model=model, system=system,
                           base_url=os.getenv("OLLAMA_BASE_URL", OLLAMA_URL))
    except openai.APIConnectionError:
        raise SystemExit("No se pudo conectar con Ollama. Instálalo, arráncalo (ollama serve) "
                         f"y descarga el modelo: ollama pull {model}")


def send_groq(api_key, text, model="llama-3.1-8b-instant", system=None):
    """Groq: API con nivel gratuito (solo texto), compatible con OpenAI."""
    return send_openai(api_key, text, model=model, system=system, base_url=GROQ_URL)


PROVIDERS = {
    "openai": send_openai,
    "claude": send_claude,
    "gemini": send_gemini,
    "groq": send_groq,
    "ollama": send_ollama,
}


def process_text(provider, api_key, text, model=None, system=None):
    if provider not in PROVIDERS:
        raise ValueError(f"Proveedor no soportado: {provider}")
    return PROVIDERS[provider](api_key, text, model=model or DEFAULT_MODELS[provider], system=system)


def load_config():
    try:
        cfg = json.loads(CONFIG_PATH.read_text())
    except (OSError, ValueError):
        cfg = {}
    cfg.setdefault("keys", {})
    return cfg


def save_config(cfg):
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(CONFIG_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(cfg, f, indent=2)
    os.chmod(CONFIG_PATH, 0o600)


def get_key(provider, api_key=None):
    """Clave por argumento, variable de entorno o la guardada con --setup."""
    if ENV_KEYS[provider] is None:
        return "local"
    return api_key or os.getenv(ENV_KEYS[provider]) or load_config()["keys"].get(provider)


def yes_no(question, default=False):
    answer = input(f"{question} [{'S/n' if default else 's/N'}] ").strip().lower()
    return default if not answer else answer.startswith(("s", "y"))


def ask_key(provider, cfg):
    label, url, steps = KEY_INFO[provider]
    tipo = "prueba gratis limitada, luego de pago" if provider == "audd" else "de pago" if provider in PAID else "gratis"
    print(f"\n--- {label} ({tipo}) ---")
    if cfg["keys"].get(provider) and not yes_no("Ya tienes una clave guardada. ¿Reemplazarla?"):
        return
    if not yes_no(f"¿Tienes una API key de {label}?"):
        print(f"1. Entra a {url}\n2. {steps}\n3. Copia la clave.")
        if yes_no("¿Abro el enlace en tu navegador?", default=True):
            webbrowser.open(url)
    key = getpass.getpass("Pega la clave aquí (no se verá; Enter para saltar): ").strip()
    if not key:
        print("Saltado.")
    elif " " in key:
        print("Esa clave no parece válida (tiene espacios). Saltado.")
    else:
        cfg["keys"][provider] = key
        save_config(cfg)
        print("Clave guardada.")


def run_setup():
    """Asistente: API principal gratis, respaldo gratis y respaldo de pago."""
    cfg = load_config()
    print("Configuración de APIs. Se usan en orden: si una falla o se agota, pasa a la siguiente.")
    print(f"Las claves se guardan solo en tu equipo: {CONFIG_PATH}")
    ask_key("gemini", cfg)
    print("\nAhora un respaldo gratis, por si la principal se agota.")
    ask_key("groq", cfg)
    print("\nPor último, un respaldo de pago (opcional). Solo se usa si los gratuitos fallan y puede costar dinero.")
    choice = input("1) OpenAI   2) Claude (Anthropic)   Enter) saltar: ").strip()
    if choice in ("1", "2"):
        ask_key("openai" if choice == "1" else "claude", cfg)
    print("\nOpcional: reconocer canciones por huella de audio (--identify) con AudD. "
          "Tiene una prueba gratis limitada (unas 300 consultas) y después es de pago.")
    if yes_no("¿Quieres configurarlo?"):
        ask_key("audd", cfg)
    cfg["order"] = [p for p in DEFAULT_ORDER if cfg["keys"].get(p)]
    save_config(cfg)
    print("\nOrden de uso: " + (" → ".join(cfg["order"]) or "ninguna API configurada"))


def provider_chain(provider):
    """Con 'auto': todas las APIs con clave, gratis primero. Si no, solo la indicada."""
    if provider != "auto":
        return [provider]
    order = load_config().get("order", [])
    names = order + [p for p in DEFAULT_ORDER if p not in order]
    return [p for p in names if get_key(p)]


def listener_chain(main_provider, listener=None):
    if listener:
        return [listener]
    chain = [main_provider] if main_provider in LISTENERS else []
    chain += [n for n in ("gemini", "openai") if n not in chain and get_key(n)]
    return chain + ["local"]


def process_with_fallback(chain, args, text, system):
    for i, name in enumerate(chain):
        key = get_key(name, args.api_key if name == args.provider else None)
        if not key:
            continue
        if name in PAID and i > 0:
            print(f"Las APIs anteriores fallaron; usando {name} (de pago).")
        try:
            model = args.model if args.provider != "auto" else None
            return name, process_text(name, key, text, model=model, system=system)
        except Exception as e:
            print(f"{name} falló: {str(e)[:200]}", file=sys.stderr)
    raise SystemExit("Ninguna API pudo responder. Revisa tus claves con: python audio_skill.py --setup")


def listen_with_fallback(args, wav_path, main_provider):
    names = listener_chain(main_provider, args.listener)
    for i, name in enumerate(names):
        key = get_key(name, args.api_key if name == args.provider else None)
        if not key:
            continue
        if name in PAID and i > 0:
            print(f"Los oyentes anteriores fallaron; usando {name} (de pago).")
        print(f"Escuchando con {name}...")
        try:
            return name, LISTENERS[name](key, wav_path, LISTEN_PROMPT)
        except Exception as e:
            print(f"{name} falló al escuchar: {str(e)[:200]}", file=sys.stderr)
    return None, None


def build_prompt(context, history, question):
    parts = [context]
    for q, a in history:
        parts.append(f"Pregunta anterior: {q}\nRespuesta: {a}")
    parts.append(f"Pregunta: {question}")
    return "\n\n".join(parts)


def do_identify(args, wav_path):
    token = get_key("audd", args.audd_token)
    if not token:
        print("Falta el token de AudD para --identify. Configúralo con: python audio_skill.py --setup")
        return None
    print("Identificando la canción por huella de audio (AudD)...")
    try:
        song = identify_song(token, wav_path)
    except Exception as e:
        print(f"No se pudo identificar: {str(e)[:200]}", file=sys.stderr)
        return None
    if not song:
        print("AudD no reconoce esta canción (puede ser un tramo sin música, un cover o una canción poco conocida).")
        return None
    print(f"\n=== CANCIÓN IDENTIFICADA ===\n{describe_song(song)}\n")
    return song


def handle_audio(wav_path, args):
    """Transcribe, opcionalmente 'escucha' y envía a la IA. Sirve para --file y --mic."""
    song = None
    if args.identify or args.identify_only:
        song = do_identify(args, wav_path)
        if args.identify_only:
            return song

    model_w = load_whisper(args.whisper_model)
    print("Transcribiendo...")
    text, lang, segments = transcribe(model_w, wav_path, args.language)
    print(f"\n=== TRANSCRIPCIÓN ({lang}) ===\n{text}\n")

    if args.transcribe_only:
        return text

    chain = provider_chain(args.provider)
    main_provider = chain[0] if chain else args.provider
    context = f"Transcripción del audio (Whisper):\n{text}"
    if song:
        context += f"\n\nCanción identificada por huella de audio (AudD): {describe_song(song)}"
    system = args.system

    if args.listen:
        print("Analizando audio...")
        report = analyze_audio(wav_path, segments)
        print(f"\n=== ANÁLISIS LOCAL ===\n{report}\n")

        listener, description = listen_with_fallback(args, wav_path, main_provider)
        context += f"\n\nAnálisis técnico (librosa):\n{report}"
        if description:
            print(f"\n=== LO QUE SE OYE ({listener}) ===\n{description}\n")
            context += f"\n\nDescripción de un modelo que escuchó el audio ({listener}):\n{description}"
            if listener == main_provider and not (args.ask or args.chat or args.system):
                return description
        else:
            print("Ningún oyente pudo escuchar el audio; sigo con la transcripción y el análisis.")
        system = system or LISTEN_SYSTEM

    if not any(get_key(p, args.api_key if p == args.provider else None) for p in chain):
        quien = "ninguna API" if args.provider == "auto" else f"la API {args.provider}"
        print(f"No hay clave configurada para {quien}. Configúrala con: python audio_skill.py --setup")
        return text

    history = []

    def ask(question):
        print("Enviando...")
        used, answer = process_with_fallback(chain, args, build_prompt(context, history, question), system)
        print(f"\n=== RESPUESTA ({used}) ===\n{answer}\n")
        history.append((question, answer))
        return answer

    if not (args.listen or args.ask or args.chat):
        print("Enviando...")
        used, response = process_with_fallback(chain, args, text, system)
        print(f"\n=== RESPUESTA ({used}) ===\n{response}\n")
        return response

    response = ask(args.ask or "Describe y resume lo que se oye en el audio.") if (args.ask or not args.chat) else None
    while args.chat:
        try:
            question = input("Tú> ").strip()
        except EOFError:
            break
        if not question:
            break
        response = ask(question)
    return response


def run_file(path, args):
    wav = to_wav(path, args.max_seconds if args.listen else None)
    try:
        return handle_audio(wav, args)
    finally:
        os.unlink(wav)


def run_mic(args):
    audio = record_microphone(args.duration)
    if audio is None:
        print("No se capturó audio.")
        return
    wav = save_array(audio, args.max_seconds if args.listen else None)
    try:
        return handle_audio(wav, args)
    finally:
        os.unlink(wav)


def main():
    parser = argparse.ArgumentParser(description="Audio skill para Claude y OpenAI")
    parser.add_argument("--file", "-f", help="Archivo de video o audio")
    parser.add_argument("--mic", action="store_true", help="Usar micrófono en tiempo real")
    parser.add_argument("--duration", type=float, help="Segundos de grabación")
    parser.add_argument("--setup", action="store_true", help="Configurar las API keys (principal, respaldo y de pago)")
    parser.add_argument("--provider", choices=["auto"] + list(PROVIDERS), default="auto",
                        help="auto = usa las APIs configuradas en orden (gratis primero) y pasa a la siguiente si una falla")
    parser.add_argument("--model", help="Modelo de IA (solo con un --provider concreto)")
    parser.add_argument("--system", help="Prompt del sistema")
    parser.add_argument("--transcribe-only", action="store_true", help="Solo transcribir")
    parser.add_argument("--whisper-model", default="base", choices=["tiny", "base", "small", "medium", "large"])
    parser.add_argument("--language", default="es",
                        help="Idioma hablado/cantado (es, en, ...) o 'auto' para detectarlo. Por defecto es")
    parser.add_argument("--api-key", help="API key del proveedor")
    parser.add_argument("--identify", action="store_true",
                        help="Reconocer la canción por huella de audio (AudD) y añadirla al contexto")
    parser.add_argument("--identify-only", action="store_true", help="Solo reconocer la canción, sin transcribir")
    parser.add_argument("--audd-token", help="Token de AudD (o AUDD_API_TOKEN, o --setup)")
    parser.add_argument("--listen", action="store_true",
                        help="Escuchar el audio: análisis local + descripción de un modelo con audio nativo")
    parser.add_argument("--listener", choices=list(LISTENERS),
                        help="Quién escucha el audio: gemini/openai (nube) o local (gratis, sin conexión). "
                             "Por defecto el primero disponible, con respaldo automático")
    parser.add_argument("--ask", help="Pregunta concreta sobre el audio")
    parser.add_argument("--chat", action="store_true", help="Seguir preguntando por texto sobre el audio")
    parser.add_argument("--max-seconds", type=float, default=300, help="Máximo de segundos a analizar con --listen")
    args = parser.parse_args()

    if args.setup:
        run_setup()
    if not (args.file or args.mic):
        if not args.setup:
            parser.print_help()
        return

    check_ffmpeg()

    if not (args.transcribe_only or args.identify_only):
        if args.listener and ENV_KEYS[args.listener] and not get_key(args.listener, args.api_key if args.listener == args.provider else None):
            print(f"Falta API key para {args.listener} (variable {ENV_KEYS[args.listener]}), necesaria para --listener {args.listener}. "
                  "Configúrala con --setup")
            sys.exit(1)
        if args.provider == "auto" and not provider_chain("auto") and sys.stdin.isatty():
            print("No hay ninguna API configurada. Vamos a configurarlas (puedes saltar cualquier paso).")
            run_setup()

    if args.file:
        run_file(args.file, args)
    else:
        run_mic(args)


if __name__ == "__main__":
    main()
