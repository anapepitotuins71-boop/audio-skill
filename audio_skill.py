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
import os
import subprocess
import sys
import tempfile
import time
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
    "ollama": None,
    "local": None,
}
LISTEN_MODELS = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-audio-preview",
}
LOCAL_LISTEN_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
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


def transcribe(model, audio_path):
    result = model.transcribe(audio_path, language="es")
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


def get_key(provider, api_key=None):
    if ENV_KEYS[provider] is None:
        return "local"
    return api_key or os.getenv(ENV_KEYS[provider])


def choose_listener(provider, listener=None):
    if listener:
        return listener
    if provider in LISTENERS:
        return provider
    for name in ("gemini", "openai"):
        if os.getenv(ENV_KEYS[name]):
            return name
    return "local"


def build_prompt(context, history, question):
    parts = [context]
    for q, a in history:
        parts.append(f"Pregunta anterior: {q}\nRespuesta: {a}")
    parts.append(f"Pregunta: {question}")
    return "\n\n".join(parts)


def handle_audio(wav_path, args):
    """Transcribe, opcionalmente 'escucha' y envía a la IA. Sirve para --file y --mic."""
    model_w = load_whisper(args.whisper_model)
    print("Transcribiendo...")
    text, lang, segments = transcribe(model_w, wav_path)
    print(f"\n=== TRANSCRIPCIÓN ({lang}) ===\n{text}\n")

    if args.transcribe_only:
        return text

    context = f"Transcripción del audio (Whisper):\n{text}"
    system = args.system
    listener = None

    if args.listen:
        print("Analizando audio...")
        report = analyze_audio(wav_path, segments)
        print(f"\n=== ANÁLISIS LOCAL ===\n{report}\n")

        listener = choose_listener(args.provider, args.listener)
        print(f"Escuchando con {listener}...")
        description = LISTENERS[listener](get_key(listener, args.api_key if listener == args.provider else None),
                                          wav_path, LISTEN_PROMPT)
        print(f"\n=== LO QUE SE OYE ({listener}) ===\n{description}\n")

        context += f"\n\nAnálisis técnico (librosa):\n{report}\n\nDescripción de un modelo que escuchó el audio ({listener}):\n{description}"
        system = system or LISTEN_SYSTEM
        if listener == args.provider and not (args.ask or args.chat or args.system):
            return description

    key = get_key(args.provider, args.api_key)
    if not key:
        print(f"Falta API key para {args.provider}")
        return text

    history = []

    def ask(question):
        prompt = build_prompt(context, history, question)
        print(f"Enviando a {args.provider}...")
        answer = process_text(args.provider, key, prompt, model=args.model, system=system)
        print(f"\n=== RESPUESTA ({args.provider}) ===\n{answer}\n")
        history.append((question, answer))
        return answer

    if not (args.listen or args.ask or args.chat):
        print(f"Enviando a {args.provider}...")
        response = process_text(args.provider, key, text, model=args.model, system=system)
        print(f"\n=== RESPUESTA ({args.provider}) ===\n{response}\n")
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
    parser.add_argument("--provider", choices=list(PROVIDERS), default="openai")
    parser.add_argument("--model", help="Modelo de IA")
    parser.add_argument("--system", help="Prompt del sistema")
    parser.add_argument("--transcribe-only", action="store_true", help="Solo transcribir")
    parser.add_argument("--whisper-model", default="base", choices=["tiny", "base", "small", "medium", "large"])
    parser.add_argument("--api-key", help="API key del proveedor")
    parser.add_argument("--listen", action="store_true",
                        help="Escuchar el audio: análisis local + descripción de un modelo con audio nativo")
    parser.add_argument("--listener", choices=list(LISTENERS),
                        help="Quién escucha el audio: gemini/openai (nube) o local (gratis, sin conexión). "
                             "Por defecto gemini u openai si hay clave, si no local")
    parser.add_argument("--ask", help="Pregunta concreta sobre el audio")
    parser.add_argument("--chat", action="store_true", help="Seguir preguntando por texto sobre el audio")
    parser.add_argument("--max-seconds", type=float, default=300, help="Máximo de segundos a analizar con --listen")
    args = parser.parse_args()

    if not (args.file or args.mic):
        parser.print_help()
        return

    check_ffmpeg()

    if args.listen and not args.transcribe_only:
        listener = choose_listener(args.provider, args.listener)
        if not get_key(listener, args.api_key if listener == args.provider else None):
            print(f"Falta API key para {listener} (variable {ENV_KEYS[listener]}), necesaria para --listen")
            sys.exit(1)

    if args.file:
        run_file(args.file, args)
    else:
        run_mic(args)


if __name__ == "__main__":
    main()
