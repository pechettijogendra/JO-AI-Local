"""Phase 4 tests: offline recorder, faster-whisper engine (mocked), TTS engine, live mode."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import threading
import time
import types
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from jo_ai.agent.config import Config
from jo_ai.app import JOApp
from jo_ai.voice import live, recorder, tts, whisper_stt
from jo_ai.voice.recorder import MicRecorder, RecorderError, load_wav, save_wav


def _tone(seconds: float = 0.5, freq: float = 440.0, rate: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * rate), dtype=np.float32) / rate
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class RecorderTests(unittest.TestCase):
    def test_save_and_load_wav_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            pcm = _tone(0.25)
            path = save_wav(Path(tmp) / "a.wav", pcm)
            self.assertEqual(path.suffix, ".wav")
            loaded, rate = load_wav(path)
            self.assertEqual(rate, 16000)
            self.assertEqual(loaded.dtype, np.float32)
            self.assertEqual(loaded.size, pcm.size)
            self.assertLess(float(np.max(np.abs(loaded - pcm))), 0.001)

    def test_load_wav_rejects_non_16bit(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = Path(tmp) / "24bit.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(3)
                wav.setframerate(16000)
                wav.writeframes(b"\x00" * 12)
            with self.assertRaises(RecorderError):
                load_wav(path)

    def test_mic_recorder_records_until_cancel_and_maps_errors(self) -> None:
        blocks = np.full((800, 1), 0.05, dtype=np.float32)
        calls = {"read": 0}

        class FakeStream:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

            def start(self):
                pass

            def read(self, n):
                calls["read"] += 1
                return blocks, False

            def stop(self):
                pass

            def close(self):
                pass

        fake_sd = types.SimpleNamespace(
            InputStream=FakeStream,
            default=types.SimpleNamespace(device=(0, 0)),
            query_devices=lambda *a, **k: {"name": "Fake Mic", "max_input_channels": 1, "default_samplerate": 16000},
        )
        cancel = threading.Event()
        cancel.set()
        with patch.dict(sys.modules, {"sounddevice": fake_sd}):
            pcm = MicRecorder().record(max_seconds=1.0, cancel_event=cancel)
            self.assertEqual(pcm.size, 0)
            self.assertEqual(calls["read"], 0)

            # Stops after silence following voice: feed loud blocks then silence.
            cancel2 = threading.Event()
            seq = [
                (np.full((800, 1), 0.2, dtype=np.float32), False),
                (np.full((800, 1), 0.0, dtype=np.float32), False),
            ]

            class SeqStream(FakeStream):
                def read(self, n):
                    return seq.pop(0) if seq else (np.zeros((800, 1), dtype=np.float32), False)

            fake_sd.InputStream = SeqStream
            pcm2 = MicRecorder().record(max_seconds=1.2, cancel_event=cancel2, min_seconds=0.05, silence_seconds=0.05)
            self.assertGreater(pcm2.size, 0)
            self.assertEqual(load_wav.__module__, "jo_ai.voice.recorder")

    def test_mic_recorder_error_is_actionable(self) -> None:
        class BrokenStream:
            def __init__(self, **kwargs):
                raise RuntimeError("device busy")

        fake_sd = types.SimpleNamespace(InputStream=BrokenStream)
        with patch.dict(sys.modules, {"sounddevice": fake_sd}):
            with self.assertRaises(RecorderError) as ctx:
                MicRecorder().record(max_seconds=1.0)
        self.assertIn("device busy", str(ctx.exception))
        self.assertIn("microphone", str(ctx.exception).lower())

    def test_mic_status_reports_device_and_missing_package(self) -> None:
        fake_sd = types.SimpleNamespace(
            default=types.SimpleNamespace(device=(2, 1)),
            query_devices=lambda i: {"name": "Fake Array", "max_input_channels": 2, "default_samplerate": 48000},
        )
        with patch.dict(sys.modules, {"sounddevice": fake_sd}):
            status = recorder.mic_status()
        self.assertTrue(status["available"])
        self.assertEqual(status["device"], "Fake Array")

        class Pair:
            def __getitem__(self, i):
                return (2, 1)[i]

        fake_sd_pair = types.SimpleNamespace(
            default=types.SimpleNamespace(device=Pair()),
            query_devices=lambda i: {"name": "Fake Array", "max_input_channels": 2, "default_samplerate": 48000},
        )
        with patch.dict(sys.modules, {"sounddevice": fake_sd_pair}):
            status = recorder.mic_status()
        self.assertTrue(status["available"])
        self.assertEqual(status["device"], "Fake Array")

        with patch.dict(sys.modules, {"sounddevice": None}):
            status = recorder.mic_status()
        self.assertFalse(status["available"])
        self.assertIn("sounddevice", status["error"])

    def test_missing_sounddevice_raises_recorder_error(self) -> None:
        with patch.dict(sys.modules, {"sounddevice": None}):
            with self.assertRaisesRegex(RecorderError, "sounddevice"):
                MicRecorder().record(max_seconds=1.0)


class _FakeSegment:
    def __init__(self, start: float, end: float, text: str) -> None:
        self.start = start
        self.end = end
        self.text = text


class _FakeInfo:
    language = "en"
    duration = 1.0


class _FakeWhisperModel:
    instances = []
    transcribe_calls = []

    def __init__(self, name, device="cpu", compute_type="int8"):
        self.name = name
        self.device = device
        self.compute_type = compute_type
        type(self).instances.append(self)

    def transcribe(self, samples, language=None, beam_size=1, vad_filter=True):
        type(self).transcribe_calls.append(
            {"samples": np.asarray(samples), "language": language, "beam_size": beam_size, "vad_filter": vad_filter}
        )
        return iter([_FakeSegment(0.0, 0.6, " Hello world."), _FakeSegment(0.6, 1.0, " From JO.")]), _FakeInfo()


class WhisperEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        whisper_stt.reset_models()
        _FakeWhisperModel.instances = []
        _FakeWhisperModel.transcribe_calls = []
        self._fake_module = types.SimpleNamespace(WhisperModel=_FakeWhisperModel)

    def tearDown(self) -> None:
        whisper_stt.reset_models()

    def test_transcribe_wav_bytes_and_model_is_cached_once(self) -> None:
        pcm = _tone(0.5)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = save_wav(Path(tmp) / "speech.wav", pcm)
            raw = path.read_bytes()
        with patch.dict(sys.modules, {"faster_whisper": self._fake_module}):
            first = whisper_stt.transcribe(raw, model_name="base.en")
            second = whisper_stt.transcribe(pcm, model_name="base.en")
            third = whisper_stt.transcribe(str(Path("nope")) if False else pcm, model_name="tiny.en")

        self.assertEqual(first["text"], "Hello world. From JO.")
        self.assertEqual(second["text"], "Hello world. From JO.")
        self.assertEqual(first["model"], "base.en")
        self.assertEqual(len(_FakeWhisperModel.instances), 2)  # base.en loaded once, tiny.en once
        self.assertEqual(_FakeWhisperModel.instances[0].name, "base.en")
        self.assertEqual(_FakeWhisperModel.instances[1].name, "tiny.en")
        self.assertTrue(whisper_stt.is_loaded("base.en"))
        self.assertEqual(sorted(whisper_stt.loaded_models()), ["base.en", "tiny.en"])
        self.assertEqual(_FakeWhisperModel.transcribe_calls[0]["samples"].dtype, np.float32)
        self.assertEqual(_FakeWhisperModel.transcribe_calls[0]["samples"].ndim, 1)
        self.assertEqual(len(third["segments"]), 2)

    def test_resamples_non_16k_audio(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = Path(tmp) / "8k.wav"
            pcm8k_i16 = (np.clip(_tone(0.5, rate=8000), -1, 1) * 32767).astype("<i2").tobytes()
            with wave.open(str(path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(8000)
                wav.writeframes(pcm8k_i16)
            with patch.dict(sys.modules, {"faster_whisper": self._fake_module}):
                whisper_stt.transcribe(path, model_name="base.en")
        passed = _FakeWhisperModel.transcribe_calls[0]["samples"]
        self.assertEqual(passed.size, 8000)  # 0.5s at 16 kHz

    def test_empty_and_non_wav_inputs_raise(self) -> None:
        with self.assertRaisesRegex(whisper_stt.WhisperError, "empty"):
            whisper_stt.transcribe(np.zeros(0, dtype=np.float32))
        with self.assertRaises(whisper_stt.WhisperError):
            whisper_stt.transcribe(b"not a wav")

    def test_load_failure_is_wrapped_and_recorded(self) -> None:
        class BoomModel:
            def __init__(self, *a, **k):
                raise OSError("model download failed")

        with patch.dict(sys.modules, {"faster_whisper": types.SimpleNamespace(WhisperModel=BoomModel)}):
            with self.assertRaises(whisper_stt.WhisperError) as ctx:
                whisper_stt.transcribe(_tone(0.1), model_name="base.en")
        self.assertIn("model download failed", str(ctx.exception))
        self.assertIn("download", str(ctx.exception).lower())
        self.assertIn("model download failed", whisper_stt.status()["last_error"])
        self.assertFalse(whisper_stt.is_loaded("base.en"))

    def test_missing_package_reports_install_hint(self) -> None:
        with patch.dict(sys.modules, {"faster_whisper": None}):
            self.assertFalse(whisper_stt.is_available())
            with self.assertRaisesRegex(whisper_stt.WhisperError, "faster-whisper"):
                whisper_stt.transcribe(_tone(0.1))

    def test_transcribe_failure_is_wrapped(self) -> None:
        class FailingModel(_FakeWhisperModel):
            def transcribe(self, *a, **k):
                raise RuntimeError("decoder exploded")

        with patch.dict(sys.modules, {"faster_whisper": types.SimpleNamespace(WhisperModel=FailingModel)}):
            with self.assertRaisesRegex(whisper_stt.WhisperError, "transcription failed"):
                whisper_stt.transcribe(_tone(0.1), model_name="base.en")


class TtsEngineTests(unittest.TestCase):
    def test_engine_reuses_persistent_sapi_and_reports_status(self) -> None:
        dispatched = []
        spoken = []

        class FakeStatus:
            RunningState = 2

        class FakeVoice:
            Status = FakeStatus()

            def Speak(self, text, flags):
                spoken.append((text, flags))

        def dispatch(prog_id):
            dispatched.append(prog_id)
            return FakeVoice()

        fake_win32 = types.ModuleType("win32com")
        fake_client = types.ModuleType("win32com.client")
        fake_client.Dispatch = dispatch
        fake_win32.client = fake_client
        engine = tts.TtsEngine()
        with patch.dict(sys.modules, {"win32com": fake_win32, "win32com.client": fake_client}):
            first = engine.speak("hello", interrupt=True)
            second = engine.speak("again", interrupt=False)
            speaking = engine.is_speaking()
            stopped = engine.stop()
            status = engine.status()

        self.assertEqual(first["engine"], "sapi")
        self.assertTrue(first["ok"])
        self.assertEqual(second["engine"], "sapi")
        self.assertEqual(len(dispatched), 2)  # one for Speak, one in stop(); engine reused its speaker
        self.assertEqual(spoken[0], ("hello", 3))  # async | purge
        self.assertEqual(spoken[1], ("again", 1))  # async only
        self.assertIn(("", 2), spoken)
        self.assertTrue(speaking)
        self.assertTrue(stopped)
        self.assertEqual(status["engine"], "sapi")
        self.assertTrue(status["speaking"])

    def test_empty_text_skips_speech(self) -> None:
        engine = tts.TtsEngine()
        status = engine.speak("   ")
        self.assertTrue(status["ok"])
        self.assertTrue(status["skipped"])

    def test_fallback_reports_failure_cleanly(self) -> None:
        engine = tts.TtsEngine()
        with patch.dict(sys.modules, {"win32com": None, "win32com.client": None}):
            with patch("jo_ai.voice.tts.subprocess.run") as run:
                run.side_effect = OSError("powershell missing")
                status = engine.speak("hello")
        self.assertFalse(status["ok"])
        self.assertEqual(status["engine"], "system_speech")
        self.assertIn("failed", status["error"])


class LiveTranscriberTests(unittest.TestCase):
    def test_chunks_are_transcribed_and_stop_flushes_tail(self) -> None:
        emitted: list[tuple[str, bool]] = []
        captured_callback = {}
        transcription_inputs = []

        class FakeInputStream:
            def __init__(self, **kwargs):
                captured_callback.update(kwargs)
                self.kwargs = kwargs

            def start(self):
                pass

            def stop(self):
                pass

            def close(self):
                pass

        fake_sd = types.SimpleNamespace(InputStream=FakeInputStream)
        with patch.dict(sys.modules, {"sounddevice": fake_sd, "faster_whisper": types.SimpleNamespace(WhisperModel=_FakeWhisperModel)}):
            with patch("jo_ai.voice.live.whisper_stt.transcribe", side_effect=lambda s, model_name="base.en": (transcription_inputs.append(len(s)) or {"text": f"chunk{len(transcription_inputs)}"})):
                transcriber = live.LiveTranscriber(lambda t, f: emitted.append((t, f)), model_name="base.en", window_seconds=1.0)
                transcriber.start()
                self.assertTrue(transcriber.is_running)
                cb = captured_callback["callback"]
                one_second = np.full((16000, 1), 0.1, dtype=np.float32)
                cb(one_second, 16000, None, None)
                deadline = time.time() + 4.0
                while time.time() < deadline and not emitted:
                    time.sleep(0.05)
                # Feed a 0.5s tail then stop → final flush
                cb(np.full((8000, 1), 0.1, dtype=np.float32), 8000, None, None)
                status = transcriber.stop()

        self.assertGreaterEqual(len(transcription_inputs), 2)
        self.assertTrue(emitted)
        self.assertFalse(emitted[0][1])
        self.assertTrue(any(final for _, final in emitted))
        self.assertFalse(status["running"])

    def test_start_without_whisper_raises(self) -> None:
        with patch("jo_ai.voice.live.whisper_stt.is_available", return_value=False):
            with self.assertRaisesRegex(RecorderError, "faster-whisper"):
                live.LiveTranscriber(lambda t, f: None).start()


class SttListenTests(unittest.TestCase):
    def test_listen_whisper_returns_text_and_handles_cancel_and_empty(self) -> None:
        from jo_ai.voice import stt

        cancel = threading.Event()
        cancel.set()
        with patch("jo_ai.voice.recorder.MicRecorder") as rec:
            self.assertIsNone(stt.listen_whisper(cancel_event=cancel))
        rec.assert_not_called()

        with patch("jo_ai.voice.recorder.MicRecorder") as rec:
            rec.return_value.record.return_value = _tone(0.2)
            with patch("jo_ai.voice.whisper_stt.transcribe", return_value={"text": "  hello there "}) as tr:
                self.assertEqual(stt.listen_whisper(timeout=5, model_name="tiny.en"), "hello there")
            self.assertEqual(tr.call_args.kwargs["model_name"], "tiny.en")

        with patch("jo_ai.voice.recorder.MicRecorder") as rec:
            rec.return_value.record.return_value = np.zeros(0, dtype=np.float32)
            with patch("jo_ai.voice.whisper_stt.transcribe") as tr:
                self.assertIsNone(stt.listen_whisper(timeout=5))
            tr.assert_not_called()

    def test_app_listen_prefers_whisper_when_configured_and_available(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = Config(Path(tmp) / "c.json")
            app = JOApp(tmp, config=cfg, history_db_path=str(Path(tmp) / "h.db"))
            app.enable_microphone = True
            with patch("jo_ai.voice.whisper_stt.is_available", return_value=True):
                with patch("jo_ai.app.listen_whisper", return_value="whisper text") as lw:
                    with patch("jo_ai.app.listen_once") as lo:
                        self.assertEqual(app.listen(timeout=7), "whisper text")
            lw.assert_called_once()
            lo.assert_not_called()
            self.assertEqual(lw.call_args.kwargs["model_name"], "base.en")

            cfg.set("stt_engine", "system")
            with patch("jo_ai.app.listen_once", return_value="legacy text") as lo:
                self.assertEqual(app.listen(timeout=7), "legacy text")
            lo.assert_called_once_with(timeout=7, cancel_event=None)

            cfg.set("stt_engine", "whisper")
            with patch("jo_ai.voice.whisper_stt.is_available", return_value=False):
                with patch("jo_ai.app.listen_once", return_value="fallback text") as lo:
                    self.assertEqual(app.listen(timeout=7), "fallback text")

    def test_app_voice_status_and_transcribe_audio(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            cfg = Config(Path(tmp) / "c.json")
            app = JOApp(tmp, config=cfg, history_db_path=str(Path(tmp) / "h.db"))
            status = app.voice_status()
            self.assertEqual(set(status), {"microphone", "stt", "tts", "permissions"})
            self.assertEqual(status["stt"]["model"], "base.en")
            self.assertIn("speaking", status["tts"])
            with patch("jo_ai.voice.whisper_stt.transcribe", return_value={"text": "hi", "model": "base.en"}) as tr:
                self.assertEqual(app.transcribe_audio(b"abc")["text"], "hi")
            tr.assert_called_once()


if __name__ == "__main__":
    unittest.main()
