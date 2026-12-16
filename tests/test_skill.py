#!/usr/bin/env python3
"""Pruebas de audio_skill.py sin red, sin claves y sin descargar modelos.

Simula Whisper, transformers, las APIs y AudD. Necesita: numpy, soundfile,
librosa, openai y ffmpeg. Uso: python tests/test_skill.py
"""

import builtins
import getpass
import glob
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import urllib.request
import webbrowser
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="audio_skill_test_"))
os.environ["AUDIO_SKILL_CONFIG"] = str(TMP / "cfg" / "config.json")
for k in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AUDD_API_TOKEN"):
    os.environ.pop(k, None)
sys.path.insert(0, str(ROOT))

# Whisper falso: no se descarga ningún modelo
fake_whisper = types.ModuleType("whisper")


class FakeModel:
    def transcribe(self, path, language="es"):
        assert os.path.exists(path)
        return {"text": " hola mundo", "language": "es",
                "segments": [{"start": 0, "end": 3, "no_speech_prob": 0.1},
                             {"start": 3, "end": 8, "no_speech_prob": 0.9}]}


fake_whisper.load_model = lambda name: FakeModel()
sys.modules["whisper"] = fake_whisper

import audio_skill as a  # noqa: E402

a.check_ffmpeg = lambda: None


def run(*argv):
    sys.argv = ["audio_skill.py", *argv]
    return a.main()


# Audio sintético: La + Mi con clicks a 120 BPM, 12 s; y un video con ese audio
sr = 16000
t = np.arange(12 * sr) / sr
y = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 329.63 * t)
for k in range(24):
    i = int(k * 0.5 * sr)
    y[i:i + 400] += 0.8 * np.hanning(400)
wav = str(TMP / "song.wav")
sf.write(wav, y.astype("float32"), sr)
mp4 = str(TMP / "video.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=12",
                "-i", wav, "-shortest", "-c:v", "libx264", "-c:a", "aac", mp4], check=True)

seen = {}


def spy(name):
    def f(key, text, model=None, system=None):
        seen[name] = (key, model, system, text)
        return f"resp-{name}"
    return f


def reset_providers():
    for p in ("openai", "claude", "gemini", "groq"):
        a.PROVIDERS[p] = spy(p)
    seen.clear()


def test_analyze_and_silence():
    rep = a.analyze_audio(wav, [{"start": 0, "end": 3, "no_speech_prob": 0.1}])
    assert "BPM" in rep and "Voz según Whisper: 3 s" in rep, rep
    sf.write(str(TMP / "silence.wav"), np.zeros(16000 * 5, dtype="float32"), 16000)
    rep = a.analyze_audio(str(TMP / "silence.wav"), [])
    assert "silencio" in rep and "BPM" not in rep, rep


def test_default_models():
    reset_providers()
    for p in ("openai", "claude", "gemini", "groq"):
        a.process_text(p, "k", "hola", model=None)
        assert seen[p][1] == a.DEFAULT_MODELS[p], (p, seen[p])


def test_file_listen_claude():
    reset_providers()
    calls = {}
    a.LISTENERS["gemini"] = lambda key, w, prompt: (calls.setdefault("wav", w), "Piano suave, ánimo tranquilo")[1]
    os.environ["GEMINI_API_KEY"] = "g"
    os.environ["ANTHROPIC_API_KEY"] = "c"
    before = set(glob.glob(tempfile.gettempdir() + "/*.wav"))
    run("--file", mp4, "--provider", "claude", "--listen", "--ask", "¿Qué suena?")
    txt = seen["claude"][3]
    assert all(s in txt for s in ("Piano suave", "BPM", "hola mundo", "¿Qué suena?"))
    assert seen["claude"][2] == a.LISTEN_SYSTEM and seen["claude"][0] == "c"
    assert not os.path.exists(calls["wav"]), "el wav temporal no se borró"
    assert os.path.exists(mp4) and not os.path.exists(mp4.replace(".mp4", ".wav"))
    assert set(glob.glob(tempfile.gettempdir() + "/*.wav")) == before


def test_chat():
    turns = []
    a.PROVIDERS["claude"] = lambda key, text, model=None, system=None: (turns.append(text), f"r{len(turns)}")[1]
    sys.stdin = io.StringIO("segunda pregunta\n\n")
    run("--file", wav, "--provider", "claude", "--listen", "--chat")
    assert len(turns) == 1 and "segunda pregunta" in turns[0] and "Piano suave" in turns[0]
    turns.clear()
    sys.stdin = io.StringIO("p1\np2\n")
    run("--file", wav, "--provider", "claude", "--listen", "--chat")
    assert len(turns) == 2 and "p1" in turns[1] and "r1" in turns[1]


def test_native_provider_returns_description():
    reset_providers()
    run("--file", wav, "--provider", "gemini", "--listen")
    assert "gemini" not in seen


def test_local_listener_default_and_missing_key():
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("OPENAI_API_KEY", None)
    assert a.listener_chain("claude") == ["local"] and a.listener_chain("gemini") == ["gemini", "local"]
    reset_providers()
    a.LISTENERS["local"] = lambda key, w, prompt: "Etiquetas: Music (90%)"
    run("--file", wav, "--provider", "claude", "--listen")
    assert "Etiquetas: Music" in seen["claude"][3]
    try:
        run("--file", wav, "--provider", "claude", "--listen", "--listener", "openai")
        raise AssertionError("debía fallar")
    except SystemExit as e:
        assert e.code == 1


def test_listen_local_with_fake_transformers():
    importlib.reload(a)
    a.check_ffmpeg = lambda: None
    ft = types.ModuleType("transformers")

    def fake_pipeline(task, model):
        assert task == "audio-classification" and model == a.LOCAL_LISTEN_MODEL
        return lambda inp, top_k=5: [{"label": "Music", "score": 0.9}, {"label": "Piano", "score": 0.5}][:top_k]

    ft.pipeline = fake_pipeline
    sys.modules["transformers"] = ft
    out = a.listen_local(None, wav, "")
    assert "Music (90%)" in out and "0:00" in out and "0:10" in out, out


def test_ollama_and_groq():
    import openai
    rec = {}

    class FakeOpenAI:
        def __init__(self, api_key=None, base_url=None):
            rec["init"] = (api_key, base_url)

        class chat:
            class completions:
                @staticmethod
                def create(model, messages):
                    rec["model"] = model
                    msg = types.SimpleNamespace(content="ok")
                    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    openai.OpenAI = FakeOpenAI
    assert a.process_text("ollama", None, "hola") == "ok"
    assert rec["init"] == ("ollama", "http://localhost:11434/v1") and rec["model"] == "llama3.2", rec
    os.environ["GROQ_API_KEY"] = "gsk-test"
    assert a.process_text("groq", a.get_key("groq"), "hola") == "ok"
    assert rec["init"] == ("gsk-test", "https://api.groq.com/openai/v1")
    assert rec["model"] == "llama-3.1-8b-instant", rec
    os.environ.pop("GROQ_API_KEY")


def clear_keys():
    for k in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AUDD_API_TOKEN"):
        os.environ.pop(k, None)


def test_setup_wizard():
    clear_keys()
    importlib.reload(a)
    a.check_ffmpeg = lambda: None
    opened = []
    webbrowser.open = lambda url: opened.append(url)
    answers = iter(["n", "s",        # Gemini: no tengo la clave -> abrir enlace
                    "s",             # Groq: sí tengo
                    "1", "s",        # de pago: OpenAI -> sí tengo
                    "n"])            # AudD: no configurar
    keys = iter(["gem-KEY", "groq-KEY", "oa-KEY"])
    builtins.input = lambda prompt="": next(answers)
    getpass.getpass = lambda prompt="": next(keys)
    a.run_setup()
    cfg = a.load_config()
    assert cfg["keys"] == {"gemini": "gem-KEY", "groq": "groq-KEY", "openai": "oa-KEY"}, cfg
    assert cfg["order"] == ["gemini", "groq", "openai"]
    assert opened == ["https://aistudio.google.com/apikey"], opened
    assert oct(os.stat(a.CONFIG_PATH).st_mode & 0o777) == "0o600"
    assert a.provider_chain("auto") == ["gemini", "groq", "openai"]


def test_provider_fallback():
    order = []

    def failing(name, exc):
        def f(key, text, model=None, system=None):
            order.append(name)
            raise exc
        return f

    a.PROVIDERS["gemini"] = failing("gemini", RuntimeError("429 quota exceeded"))
    a.PROVIDERS["groq"] = failing("groq", RuntimeError("rate limit"))
    a.PROVIDERS["openai"] = lambda key, text, model=None, system=None: (order.append("openai"), "hola")[1]
    run("--file", wav)
    assert order == ["gemini", "groq", "openai"], order


def test_listener_fallback():
    order = []

    def boom(name, msg):
        def f(k, w, p):
            order.append(name)
            raise RuntimeError(msg)
        return f

    a.LISTENERS["gemini"] = boom("L-gemini", "quota")
    a.LISTENERS["openai"] = lambda k, w, p: (order.append("L-openai"), "descripción openai")[1]
    a.PROVIDERS["gemini"] = a.PROVIDERS["groq"] = lambda key, text, model=None, system=None: (order.append("ans"), "r")[1]
    run("--file", wav, "--listen", "--ask", "¿?")
    assert order[:2] == ["L-gemini", "L-openai"], order
    a.LISTENERS["openai"] = boom("L-openai", "down")
    a.LISTENERS["local"] = lambda k, w, p: "etiquetas locales"
    order.clear()
    run("--file", wav, "--listen", "--ask", "¿?")
    assert order[:3] == ["L-gemini", "L-openai", "ans"], order


def test_no_keys_no_tty():
    os.remove(a.CONFIG_PATH)
    sys.stdin = io.StringIO("")
    run("--file", wav)


def test_transcribe_only_and_simple():
    reset_providers()
    os.environ["ANTHROPIC_API_KEY"] = "c"
    run("--file", wav, "--provider", "claude", "--transcribe-only")
    assert "claude" not in seen
    run("--file", wav, "--provider", "claude")
    assert seen["claude"][3].strip() == "hola mundo", seen["claude"][3]


def test_identify():
    sent = {}

    class FakeResp:
        def __init__(self, payload):
            self.payload = payload

        def read(self):
            return json.dumps(self.payload).encode()

        def __enter__(self):
            return self

        def __exit__(self, *x):
            pass

    def fake_urlopen(req, timeout=0):
        sent.update(url=req.full_url, ct=req.headers["Content-type"], body=req.data)
        return FakeResp(fake_urlopen.payload)

    urllib.request.urlopen = fake_urlopen
    fake_urlopen.payload = {"status": "success", "result": {
        "artist": "Artista X", "title": "Tema Y", "album": "Disco Z",
        "release_date": "1999-02-23", "song_link": "https://lis.tn/abc"}}
    long_wav = str(TMP / "long.wav")
    sf.write(long_wav, np.zeros(16000 * 60, dtype="float32") + 0.1, 16000)
    song = a.identify_song("TOKEN123", long_wav)
    assert sent["url"] == "https://api.audd.io/"
    assert b'name="api_token"\r\n\r\nTOKEN123' in sent["body"]
    assert sent["ct"].startswith("multipart/form-data; boundary=")
    assert len(sent["body"]) < 16000 * 2 * 21 + 2000, len(sent["body"])  # ~20 s, no el minuto entero
    assert a.describe_song(song).startswith("Artista X - Tema Y (Disco Z, 1999-02-23)")

    os.environ["AUDD_API_TOKEN"] = "TOKEN123"
    loaded = []
    fake_whisper.load_model = lambda n: loaded.append(n)
    importlib.reload(a)
    a.check_ffmpeg = lambda: None
    run("--file", wav, "--identify-only")
    assert not loaded, "identify-only no debe cargar Whisper"

    fake_whisper.load_model = lambda n: FakeModel()
    a.PROVIDERS["claude"] = spy("claude")
    seen.clear()
    os.environ["ANTHROPIC_API_KEY"] = "c"
    run("--file", wav, "--provider", "claude", "--identify", "--ask", "¿cuál es?")
    assert "Artista X - Tema Y" in seen["claude"][3], seen["claude"][3]

    fake_urlopen.payload = {"status": "success", "result": None}
    run("--file", wav, "--identify-only")
    fake_urlopen.payload = {"status": "error", "error": {"error_code": 901, "error_message": "limit reached"}}
    run("--file", wav, "--identify-only")
    del os.environ["AUDD_API_TOKEN"]
    run("--file", wav, "--identify-only")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items(), key=lambda kv: list(globals()).index(kv[0]))
             if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"OK  {fn.__name__}")
    print(f"\n{len(tests)} pruebas OK")
