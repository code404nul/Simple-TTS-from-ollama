import ollama
import numpy as np
import sounddevice as sd
from kokoro_onnx import Kokoro
import re

kokoro = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")


def to_float32(x):
    x = np.asarray(x)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.dtype != np.float32:
        x = x.astype(np.float32)
    return np.clip(x, -1.0, 1.0)

def fade_in(audio, sr, ms=15):
    n = int(sr * ms / 1000)
    if n > 0 and len(audio) > n:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        audio[:n] *= ramp
    return audio

def prepare_segment(audio, sr):
    prefix = np.zeros(int(sr * 0.150), dtype=np.float32)  # 150ms silence
    audio = fade_in(audio, sr, ms=15)
    return np.concatenate([prefix, audio])

def warmup(sr):
    return np.zeros(int(sr * 0.300), dtype=np.float32)  # 300ms silence

def split_sentences(text: str):
    """Découpe en phrases terminées par ponctuation."""
    return [s.strip() for s in re.findall(r'[^.?!]+[.?!]?', text) if s.strip()]


def tts_from_ollama(prompt, voice="af_heart", lang="en-us"):
    _, sr = kokoro.create("warmup", voice=voice, lang=lang)

    with sd.OutputStream(samplerate=sr, channels=1, dtype='float32') as stream:
        stream.write(warmup(sr))

        buffer = ""
        for chunk in ollama.chat(
            model="gemma3:27b-it-qat",
            messages=[{"role": "user", "content": prompt}],
            stream=True
        ):
            if "message" in chunk and "content" in chunk["message"]:
                buffer += chunk["message"]["content"].replace("*", "")

                sentences = split_sentences(buffer)
                if len(sentences) > 0:
                    for s in sentences[:-1]:
                        print(f"[TTS] {s}")
                        samples, _ = kokoro.create(s, voice=voice, lang=lang)
                        audio = to_float32(samples)
                        segment = prepare_segment(audio, sr)
                        stream.write(segment)
                    buffer = sentences[-1]

        if buffer.strip():
            print(f"[TTS] {buffer.strip()}")
            samples, _ = kokoro.create(buffer.strip(), voice=voice, lang=lang)
            audio = to_float32(samples)
            segment = prepare_segment(audio, sr)
            stream.write(segment)



tts_from_ollama("Explain the theory of relativity to a child.")
