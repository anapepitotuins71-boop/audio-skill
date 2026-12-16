#!/usr/bin/env python3
"""
Skill de audio para Claude Code y OpenAI.
Extrae audio de video o graba micrófono, lo transcribe con Whisper
y envía el texto a OpenAI, Anthropic (Claude) o Gemini.
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import sounddevice as sd
import whisper


VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv"}
SAMPLE_RATE = 16000


def check_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
    except Exception:
        print("Error: ffmpeg no está instalado. Instálalo con: sudo apt install ffmpeg")
        sys.exit(1)


def extract_audio(video_path):
    wav = str(Path(video_path).with_suffix(".wav"))
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le",
        "-ar", str(SAMPLE_RATE), "-ac", "1", wav,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return wav


def load_whisper(model_name="base"):
    print(f"Cargando Whisper ({model_name})...")
    return whisper.load_model(model_name)


def transcribe(model, audio_path):
    result = model.transcribe(audio_path, language="es")
    return result.get("text", ""), result.get("language", "es")


def record_microphone(duration=None):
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
                import time as _time
                _time.sleep(duration)
            else:
                while True:
                    import time as _time
                    _time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nGrabación detenida.")

    recording = False
    if not frames:
        return None
    return np.concatenate(frames, axis=0).flatten()


def transcribe_array(model, audio_array):
    import soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, audio_array, SAMPLE_RATE)
        tmp_path = tmp.name
    try:
        return transcribe(model, tmp_path)
    finally:
        os.unlink(tmp_path)


def send_openai(api_key, text, model="gpt-4o-mini", system=None):
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": text})
    resp = client.chat.completions.create(model=model, messages=messages)
    return resp.choices[0].message.content


def send_claude(api_key, text, model="claude-3-haiku-20240307", system=None):
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    kwargs = {"model": model, "max_tokens": 1024, "messages": [{"role": "user", "content": text}]}
    if system:
        kwargs["system"] = system
    resp = client.messages.create(**kwargs)
    return resp.content[0].text


def send_gemini(api_key, text, model="gemini-1.5-flash", system=None):
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    m = genai.GenerativeModel(model, system_instruction=system)
    return m.generate_content(text).text


PROVIDERS = {
    "openai": send_openai,
    "claude": send_claude,
    "gemini": send_gemini,
}


def process_text(provider, api_key, text, model=None, system=None):
    if provider not in PROVIDERS:
        raise ValueError(f"Proveedor no soportado: {provider}")
    return PROVIDERS[provider](api_key, text, model=model, system=system)


def run_file(path, provider, api_key, model, system, transcribe_only, whisper_model):
    model_w = load_whisper(whisper_model)

    ext = Path(path).suffix.lower()
    if ext in VIDEO_EXT:
        print("Extrayendo audio del video...")
        audio_path = extract_audio(path)
    else:
        audio_path = path

    print("Transcribiendo...")
    text, lang = transcribe(model_w, audio_path)
    print(f"\n=== TRANSCRIPCIÓN ({lang}) ===\n{text}\n")

    if transcribe_only:
        return text

    key = api_key or os.getenv(f"{provider.upper()}_API_KEY")
    if not key:
        print(f"Falta API key para {provider}")
        return text

    print(f"Enviando a {provider}...")
    response = process_text(provider, key, text, model=model, system=system)
    print(f"\n=== RESPUESTA ({provider}) ===\n{response}\n")
    return response


def run_mic(provider, api_key, model, system, duration, transcribe_only, whisper_model):
    model_w = load_whisper(whisper_model)
    audio = record_microphone(duration)
    if audio is None:
        print("No se capturó audio.")
        return

    print("Transcribiendo...")
    text, lang = transcribe_array(model_w, audio)
    print(f"\n=== TRANSCRIPCIÓN ({lang}) ===\n{text}\n")

    if transcribe_only:
        return text

    key = api_key or os.getenv(f"{provider.upper()}_API_KEY")
    if not key:
        print(f"Falta API key para {provider}")
        return text

    print(f"Enviando a {provider}...")
    response = process_text(provider, key, text, model=model, system=system)
    print(f"\n=== RESPUESTA ({provider}) ===\n{response}\n")
    return response


def main():
    check_ffmpeg()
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
    args = parser.parse_args()

    if args.file:
        run_file(args.file, args.provider, args.api_key, args.model, args.system,
                 args.transcribe_only, args.whisper_model)
    elif args.mic:
        run_mic(args.provider, args.api_key, args.model, args.system,
                args.duration, args.transcribe_only, args.whisper_model)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
