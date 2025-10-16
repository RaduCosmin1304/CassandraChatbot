#!/usr/bin/env python3
"""
Simplified user-friendly merged_chatbot.py (fixed Ollama integration)

Behavior:
 - Ask: written or voice input?
 - Get input (typed or recorded)
 - Ask: do you want voice output?
 - If yes: list voices (edge-tts preferred) and choose by number
 - Query Ollama (if available) otherwise echo
 - Print reply and (if requested) speak it in chosen voice

This version contains more robust Ollama client/model discovery and response
extraction so it actually uses the model instead of always falling back to echo.
"""
from __future__ import annotations
import os
import sys
import asyncio
import platform
import subprocess
import time
import traceback
import argparse
import json
import re
from typing import Optional, List, Dict, Any, Tuple

# Optional libs (import gracefully)
try:
    import ollama
    from ollama import Client, ResponseError  # type: ignore
except Exception:
    ollama = None
    Client = None
    ResponseError = Exception  # fallback

try:
    import edge_tts
except Exception:
    edge_tts = None

try:
    import whisper
except Exception:
    whisper = None

try:
    import speech_recognition as sr
except Exception:
    sr = None

try:
    import sounddevice as sd
    import soundfile as sf
except Exception:
    sd = None
    sf = None

try:
    import pyttsx3
except Exception:
    pyttsx3 = None

import uuid
import traceback as tbmod

# ---------- Recording & transcription helpers ----------

def record_to_wav(target_path: str, duration: int = 5, samplerate: int = 16000) -> Tuple[bool, Optional[str]]:
    if sd is None or sf is None:
        return False, "sounddevice/soundfile not installed"
    try:
        print(f"Recording {duration}s... (Speak now)")
        data = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='int16')
        sd.wait()
        sf.write(target_path, data, samplerate)
        return True, None
    except Exception:
        return False, tbmod.format_exc()

def transcribe_with_whisper_model(model_obj, wav_path: str, language: Optional[str] = None) -> Tuple[str, Optional[str]]:
    if model_obj is None:
        return "", "Whisper model not loaded"
    try:
        kwargs = {}
        if language:
            kwargs["language"] = language
        r = model_obj.transcribe(wav_path, **kwargs)
        return r.get("text", "").strip(), None
    except Exception:
        return "", tbmod.format_exc()

def transcribe_with_speech_recognition(wav_path: str, language: str = "en-US") -> Tuple[str, Optional[str]]:
    if sr is None:
        return "", "SpeechRecognition not installed"
    r = sr.Recognizer()
    try:
        with sr.AudioFile(wav_path) as source:
            audio = r.record(source)
        text = r.recognize_google(audio, language=language)
        return text, None
    except Exception:
        return "", tbmod.format_exc()

# ---------- TTS helpers ----------

async def list_edge_voices(limit: int = 80) -> List[Dict[str, Any]]:
    if edge_tts is None:
        return []
    allv = await edge_tts.list_voices()
    return allv[:limit]

def list_pyttsx3_voices() -> List[Dict[str, str]]:
    if pyttsx3 is None:
        return []
    engine = pyttsx3.init()
    vs = engine.getProperty("voices")
    out = []
    for v in vs:
        out.append({"id": getattr(v, "id", None), "name": getattr(v, "name", None)})
    return out

async def edge_tts_save_and_play(text: str, voice_shortname: str, outpath: str) -> None:
    communicator = edge_tts.Communicate(text, voice_shortname)
    await communicator.save(outpath)
    _open_file_with_default_app(outpath)

def pyttsx3_speak_with_voice(text: str, voice_id: Optional[str] = None) -> bool:
    if pyttsx3 is None:
        print("pyttsx3 not installed.")
        return False
    try:
        engine = pyttsx3.init()
        if voice_id is not None:
            try:
                engine.setProperty("voice", voice_id)
            except Exception:
                pass
        engine.say(text)
        engine.runAndWait()
        return True
    except Exception:
        print("pyttsx3 speak failed:", tbmod.format_exc())
        return False

def _open_file_with_default_app(path: str) -> None:
    system = platform.system()
    try:
        if system == "Windows":
            os.startfile(path)
        elif system == "Darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        print("Could not open media file automatically. Saved at:", path)

# ---------- Robust Ollama client / model discovery / chat call ----------

_model_re = re.compile(r"model\s*=\s*['\"]([^'\"]+)['\"]", re.IGNORECASE)
_simple_id_re = re.compile(r"([a-zA-Z0-9_\-]+:[a-zA-Z0-9_\-\.]+)")

def parse_model_from_repr(obj_repr: str) -> Optional[str]:
    m = _model_re.search(obj_repr)
    if m:
        return m.group(1)
    m2 = _simple_id_re.search(obj_repr)
    if m2:
        return m2.group(1)
    return None

def to_model_string(item: Any) -> Optional[str]:
    if isinstance(item, dict):
        for key in ("model", "name", "id"):
            val = item.get(key)
            if isinstance(val, str) and val:
                return val
        return None
    if isinstance(item, str) and item:
        if ":" in item:
            return item
        return parse_model_from_repr(item)
    for attr in ("model", "name", "id"):
        if hasattr(item, attr):
            val = getattr(item, attr)
            if isinstance(val, str) and val:
                return val
    try:
        return parse_model_from_repr(repr(item))
    except Exception:
        return None

def get_installed_models(client: Any) -> List[str]:
    models: List[str] = []
    try:
        if client is not None and hasattr(client, "list"):
            res = client.list()
            if isinstance(res, (list, tuple)):
                for it in res:
                    s = to_model_string(it)
                    if s:
                        models.append(s)
                if models:
                    return models
            if isinstance(res, dict) and "models" in res and isinstance(res["models"], list):
                for it in res["models"]:
                    s = to_model_string(it)
                    if s:
                        models.append(s)
                if models:
                    return models
            s = to_model_string(res)
            if s:
                return [s]
    except Exception:
        pass
    try:
        if ollama is not None and hasattr(ollama, "list"):
            res = ollama.list()
            if isinstance(res, (list, tuple)):
                for it in res:
                    s = to_model_string(it)
                    if s:
                        models.append(s)
                if models:
                    return models
            s = to_model_string(res)
            if s:
                return [s]
    except Exception:
        pass
    return models

def make_ollama_client(host: str = "localhost", port: int = 11434) -> Optional[Any]:
    if Client is None:
        return None
    base = f"http://{host}:{port}"
    try:
        return Client()
    except Exception:
        try:
            return Client(base_url=base)
        except Exception:
            try:
                return Client(host=base)
            except Exception:
                return None

def choose_model_for_client(client: Any, requested: Optional[str] = None) -> Optional[str]:
    # prefer requested if installed, else try defaults, else first installed
    installed = get_installed_models(client)
    if not installed:
        return None
    if requested:
        if requested in installed:
            return requested
        for m in installed:
            if m.startswith(requested):
                return m
        return None
    # default preference: llama3.2:latest if present
    if "llama3.2:latest" in installed:
        return "llama3.2:latest"
    for m in installed:
        if m.startswith("llama3.2"):
            return m
    # fallback: first
    return installed[0]

def call_ollama_chat(client: Any, model: str, messages: List[Dict[str, str]], max_tokens=20, temperature=0.2):
    opts = {"max_tokens": max_tokens, "temperature": temperature}
    try:
        return client.chat(model=model, messages=messages, options=opts)
    except TypeError:
        try:
            return client.chat(model=model, messages=messages)
        except TypeError:
            return client.chat(model, messages)
    except Exception:
        # re-raise to let caller handle/log
        raise

def extract_text_from_response(resp: Any) -> str:
    if resp is None:
        return ""
    if isinstance(resp, str):
        return resp
    # dict forms
    try:
        if isinstance(resp, dict):
            m = resp.get("message")
            if isinstance(m, dict) and isinstance(m.get("content"), str):
                return m["content"]
            if isinstance(resp.get("response"), str):
                return resp["response"]
            choices = resp.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, dict):
                    if isinstance(first.get("content"), str):
                        return first["content"]
                    mm = first.get("message")
                    if isinstance(mm, dict) and isinstance(mm.get("content"), str):
                        return mm["content"]
        # object shapes
        if hasattr(resp, "message"):
            msg = getattr(resp, "message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                return msg["content"]
            if hasattr(msg, "content"):
                return getattr(msg, "content")
        for attr in ("response", "content", "text", "output", "result"):
            if hasattr(resp, attr):
                v = getattr(resp, attr)
                if isinstance(v, str):
                    return v
                if isinstance(v, dict) and isinstance(v.get("content"), str):
                    return v["content"]
    except Exception:
        pass
    try:
        return json.dumps(resp, default=lambda o: getattr(o, "__dict__", str(o)), indent=2)
    except Exception:
        return str(resp)

# ---------- UI helpers ----------

def choose_input_mode() -> str:
    while True:
        print("\nChoose input mode:")
        print("  1) Written (type your question)")
        print("  2) Voice (record from microphone)")
        c = input("Enter 1 or 2 (default 1): ").strip() or "1"
        if c in ("1", "2"):
            return "text" if c == "1" else "voice"
        print("Please type 1 or 2.")

def choose_yes_no(prompt: str) -> bool:
    while True:
        r = input(f"{prompt} (y/n) [n]: ").strip().lower() or "n"
        if r in ("y", "n"):
            return r == "y"
        print("Please answer 'y' or 'n'.")

def choose_voice_and_backend() -> Tuple[Optional[str], str]:
    # prefer edge voices if available
    try:
        if edge_tts is not None:
            print("Loading Edge voices (this may take a moment)...")
            voices = asyncio.run(list_edge_voices(limit=80))
            if voices:
                for i, v in enumerate(voices, start=1):
                    name = v.get("DisplayName") or v.get("Name") or v.get("ShortName") or str(v)
                    locale = v.get("Locale", "")
                    print(f"  {i}) {name} ({v.get('ShortName')}) {locale}")
                while True:
                    sel = input(f"Choose voice number (1-{len(voices)}), or press Enter to cancel: ").strip()
                    if sel == "":
                        return None, ""
                    if sel.isdigit() and 1 <= int(sel) <= len(voices):
                        chosen = voices[int(sel)-1]
                        return chosen.get("ShortName"), "edge"
                    print("Invalid selection.")
    except Exception:
        print("Could not load Edge voices:", tbmod.format_exc())

    # fallback to pyttsx3
    try:
        if pyttsx3 is not None:
            vs = list_pyttsx3_voices()
            if vs:
                print("Available local voices (pyttsx3):")
                for i, v in enumerate(vs, start=1):
                    print(f"  {i}) {str(v.get('name'))[:60]}  (id: {v.get('id')})")
                while True:
                    sel = input(f"Choose voice number (1-{len(vs)}), or press Enter to cancel: ").strip()
                    if sel == "":
                        return None, ""
                    if sel.isdigit() and 1 <= int(sel) <= len(vs):
                        chosen = vs[int(sel)-1]
                        return chosen.get("id"), "pyttsx3"
                    print("Invalid selection.")
    except Exception:
        print("Could not list pyttsx3 voices:", tbmod.format_exc())

    print("No TTS voices available.")
    return None, ""

# ---------- Main flow ----------

def main():
    print("=== Simple merged_chatbot console (fixed Ollama integration) ===")

    # Prepare Ollama client & model
    client = None
    model = None
    if ollama is not None:
        try:
            client = make_ollama_client()
            model = choose_model_for_client(client, requested=None)
            if model:
                print("Ollama client ready. Model:", model)
            else:
                print("Ollama available but no model auto-selected; chat may echo.")
        except Exception:
            print("Ollama client init failed:", tbmod.format_exc())

    whisper_model = None

    while True:
        mode = choose_input_mode()
        user_text = ""
        if mode == "text":
            user_text = input("\nType your question: ").strip()
            if not user_text:
                print("No input entered; try again.")
                continue
        else:
            if sd is None or sf is None:
                print("Recording not available — sounddevice/soundfile not installed.")
                continue
            try:
                dur_raw = input("Recording duration in seconds (default 5): ").strip() or "5"
                duration = int(dur_raw)
            except Exception:
                duration = 5
            outname = f"record_{int(time.time())}.wav"
            ok, err = record_to_wav(outname, duration=duration)
            if not ok:
                print("Recording failed:", err)
                continue
            print("Recording saved to", outname)
            transcribed = ""
            if whisper is not None:
                try:
                    print("Transcribing with Whisper (may be slow)...")
                    whisper_model = whisper.load_model("tiny")
                    transcribed, terr = transcribe_with_whisper_model(whisper_model, outname, language=None)
                    if terr:
                        print("Whisper error:", terr)
                except Exception:
                    print("Whisper transcription failed:", tbmod.format_exc())
                    transcribed = ""
            if not transcribed:
                print("Falling back to online SpeechRecognition (Google).")
                ttext, terr = transcribe_with_speech_recognition(outname, language="en-US")
                if ttext:
                    transcribed = ttext
                else:
                    print("Fallback SR error:", terr)
            if not transcribed:
                print("Could not transcribe audio.")
                continue
            print("Transcribed text:", transcribed)
            user_text = transcribed

        # ask about voice output
        want_voice = choose_yes_no("Do you want voice output for the reply?")
        chosen_voice = None
        tts_backend = ""
        if want_voice:
            chosen_voice, tts_backend = choose_voice_and_backend()
            if not chosen_voice:
                print("No voice chosen — will not use TTS.")
                want_voice = False

        # send to chat (ollama) or echo
        reply = None
        if client and model:
            try:
                messages = [{"role": "user", "content": user_text}]
                resp = call_ollama_chat(client, model, messages, max_tokens=20, temperature=0.2)
                reply = extract_text_from_response(resp).strip()
            except ResponseError as re:
                print("Model error:", re)
                reply = None
            except Exception:
                print("Chat call failed:", tbmod.format_exc())
                reply = None

        if not reply:
            # If Ollama not usable, echo as before
            reply = "[echo] " + user_text

        print("\n--- Reply ---")
        print(reply)
        print("-------------\n")

        # speak if requested
        if want_voice and tts_backend:
            print("Speaking reply...")
            if tts_backend == "pyttsx3":
                ok = pyttsx3_speak_with_voice(reply, voice_id=chosen_voice)
                if not ok:
                    print("Local TTS failed.")
            elif tts_backend == "edge":
                mp3name = f"tts_{uuid.uuid4().hex}.mp3"
                try:
                    asyncio.run(edge_tts_save_and_play(reply, chosen_voice, mp3name))
                except Exception:
                    print("Edge TTS failed:", tbmod.format_exc())

        # loop again or exit?
        again = choose_yes_no("Do you want to ask another question?")
        if not again:
            print("Goodbye.")
            break

if __name__ == "__main__":
    main()
