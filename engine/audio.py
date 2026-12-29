"""Lightweight AudioManager wrapping pygame.mixer with SFX caching, music, 3D spatial pan, & synth."""

import math
import wave
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pygame


def synth_waveform(
    freq: float = 440.0,
    duration: float = 0.22,
    wave_type: str = "sine",
    volume: float = 0.45,
    decay: float = 5.0,
    sweep_to: Optional[float] = None,
    sample_rate: int = 44100,
    seed: int = 0,
) -> np.ndarray:
    """Synthesize a stereo int16 PCM waveform array `(N, 2)` for procedural SFX or WAV export."""
    n = max(int(duration * sample_rate), 1)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float64)

    if sweep_to is not None:
        # Smooth frequency sweep via integrated phase
        freqs = np.linspace(freq, sweep_to, n, dtype=np.float64)
        phase = 2.0 * math.pi * np.cumsum(freqs) / float(sample_rate)
    else:
        phase = 2.0 * math.pi * freq * t

    if wave_type == "square":
        sig = np.sign(np.sin(phase))
    elif wave_type == "triangle":
        sig = (2.0 / math.pi) * np.arcsin(np.sin(phase))
    elif wave_type == "saw":
        sig = 2.0 * ((phase / (2.0 * math.pi)) % 1.0) - 1.0
    elif wave_type == "noise":
        rng = np.random.default_rng(seed)
        sig = rng.uniform(-1.0, 1.0, size=n)
    else:  # "sine"
        sig = np.sin(phase)

    # Click-free short attack + exponential decay envelope
    attack = np.minimum(t / 0.008, 1.0)
    env = attack * np.exp(-decay * t) if decay > 0.0 else attack
    fade_out = np.minimum((duration - t) / 0.015, 1.0)
    mono = np.clip(sig * env * fade_out * float(volume), -1.0, 1.0)
    pcm = (mono * 32767.0).astype(np.int16)
    return np.column_stack((pcm, pcm))


def save_wav(path: Union[str, Path], stereo_pcm: np.ndarray, sample_rate: int = 44100) -> Path:
    """Write a stereo int16 NumPy waveform `(N, 2)` to a standard .wav file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(stereo_pcm, dtype="<i2")
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(arr.tobytes())
    return out


class AudioManager:
    """Fault-tolerant pygame.mixer wrapper: cached SFX, streaming music, stereo pan, & 3D spatial rolloff."""

    def __init__(
        self,
        frequency: int = 44100,
        channels: int = 2,
        buffer_size: int = 512,
        num_channels: int = 16,
    ):
        self.frequency = frequency
        self.available = False
        self.master_volume = 0.85
        self.sfx_volume = 0.90
        self.music_volume = 0.45
        self.muted = False

        self._sounds: Dict[str, pygame.mixer.Sound] = {}
        self._loop_channels: Dict[str, pygame.mixer.Channel] = {}
        self._music_loaded = False

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=frequency, size=-16, channels=channels, buffer=buffer_size)
            pygame.mixer.set_num_channels(num_channels)
            self.available = True
        except Exception:
            self.available = False

    def load_sound(self, key: str, path: Union[str, Path]) -> Optional[pygame.mixer.Sound]:
        if not self.available:
            return None
        if key not in self._sounds:
            self._sounds[key] = pygame.mixer.Sound(str(Path(path).resolve()))
        return self._sounds[key]

    def register_synth(
        self,
        key: str,
        freq: float = 440.0,
        duration: float = 0.22,
        wave_type: str = "sine",
        volume: float = 0.45,
        decay: float = 5.0,
        sweep_to: Optional[float] = None,
    ) -> Optional[pygame.mixer.Sound]:
        """Generate a procedural sound effect in memory and cache it under `key`."""
        if not self.available:
            return None
        pcm = synth_waveform(
            freq=freq,
            duration=duration,
            wave_type=wave_type,
            volume=volume,
            decay=decay,
            sweep_to=sweep_to,
            sample_rate=self.frequency,
        )
        snd = pygame.mixer.Sound(buffer=np.ascontiguousarray(pcm, dtype="<i2").tobytes())
        self._sounds[key] = snd
        return snd

    def _stereo_gains(self, volume: float, pan: float) -> Tuple[float, float]:
        if self.muted:
            return 0.0, 0.0
        gain = max(0.0, min(1.0, float(volume) * self.sfx_volume * self.master_volume))
        p = max(-1.0, min(1.0, float(pan)))
        # Equal-power stereo pan law
        angle = (p + 1.0) * (math.pi * 0.25)
        return gain * math.cos(angle), gain * math.sin(angle)

    def play_sfx(
        self,
        key: str,
        volume: float = 1.0,
        loops: int = 0,
        pan: float = 0.0,
        loop_id: Optional[str] = None,
    ) -> Optional[pygame.mixer.Channel]:
        if not self.available or key not in self._sounds:
            return None
        snd = self._sounds[key]
        ch = snd.play(loops=loops)
        if ch is not None:
            lg, rg = self._stereo_gains(volume, pan)
            ch.set_volume(lg, rg)
            if loop_id is not None:
                prev = self._loop_channels.get(loop_id)
                if prev is not None and prev is not ch:
                    prev.stop()
                self._loop_channels[loop_id] = ch
        return ch

    def compute_spatial(
        self,
        sound_pos: Sequence[float],
        listener_pos: Sequence[float],
        listener_right: Sequence[float],
        max_distance: float = 18.0,
    ) -> Tuple[float, float]:
        """Return `(attenuation, stereo_pan)` for a 3D sound source relative to the camera."""
        sp = np.asarray(sound_pos, dtype=np.float32)
        lp = np.asarray(listener_pos, dtype=np.float32)
        lr = np.asarray(listener_right, dtype=np.float32)
        diff = sp - lp
        dist = float(np.linalg.norm(diff))
        atten = max(0.0, 1.0 - dist / max(float(max_distance), 0.01))
        atten = atten * atten
        if dist > 1e-5:
            pan = float(np.clip(np.dot(diff / dist, lr), -1.0, 1.0))
        else:
            pan = 0.0
        return atten, pan

    def play_3d(
        self,
        key: str,
        sound_pos: Sequence[float],
        listener_pos: Sequence[float],
        listener_right: Sequence[float],
        max_distance: float = 18.0,
        volume: float = 1.0,
        loops: int = 0,
        loop_id: Optional[str] = None,
    ) -> Optional[pygame.mixer.Channel]:
        """Play a sound effect with distance attenuation and left/right stereo panning."""
        atten, pan = self.compute_spatial(sound_pos, listener_pos, listener_right, max_distance)
        if atten <= 0.002 and loops == 0:
            return None
        return self.play_sfx(key, volume=volume * atten, loops=loops, pan=pan, loop_id=loop_id)

    def update_loop_3d(
        self,
        loop_id: str,
        sound_pos: Sequence[float],
        listener_pos: Sequence[float],
        listener_right: Sequence[float],
        max_distance: float = 18.0,
        volume: float = 1.0,
    ) -> Tuple[float, float]:
        """Continuously update stereo pan & volume of a looping 3D sound channel."""
        atten, pan = self.compute_spatial(sound_pos, listener_pos, listener_right, max_distance)
        ch = self._loop_channels.get(loop_id)
        if self.available and ch is not None and ch.get_busy():
            lg, rg = self._stereo_gains(volume * atten, pan)
            ch.set_volume(lg, rg)
        return atten, pan

    def stop_loop(self, loop_id: str, fade_ms: int = 120) -> None:
        ch = self._loop_channels.pop(loop_id, None)
        if self.available and ch is not None:
            if fade_ms > 0:
                ch.fadeout(fade_ms)
            else:
                ch.stop()

    def play_music(
        self, path: Union[str, Path], volume: Optional[float] = None, loops: int = -1, fade_ms: int = 400
    ) -> None:
        if not self.available:
            return
        if volume is not None:
            self.music_volume = float(volume)
        try:
            pygame.mixer.music.load(str(Path(path).resolve()))
            self._music_loaded = True
            self._apply_music_volume()
            pygame.mixer.music.play(loops=loops, fade_ms=fade_ms)
        except Exception:
            self._music_loaded = False

    def stop_music(self, fade_ms: int = 250) -> None:
        if self.available and self._music_loaded:
            if fade_ms > 0:
                pygame.mixer.music.fadeout(fade_ms)
            else:
                pygame.mixer.music.stop()

    def _apply_music_volume(self) -> None:
        if not self.available:
            return
        vol = 0.0 if self.muted else max(0.0, min(1.0, self.music_volume * self.master_volume))
        pygame.mixer.music.set_volume(vol)

    def set_master_volume(self, volume: float) -> None:
        self.master_volume = max(0.0, min(1.0, float(volume)))
        self._apply_music_volume()

    def set_muted(self, muted: bool) -> None:
        self.muted = bool(muted)
        self._apply_music_volume()
        if self.available and self.muted:
            for ch in self._loop_channels.values():
                ch.set_volume(0.0, 0.0)

    def stop_all(self) -> None:
        if not self.available:
            return
        for ch in self._loop_channels.values():
            ch.stop()
        self._loop_channels.clear()
        pygame.mixer.stop()
        self.stop_music(fade_ms=0)

    def release(self) -> None:
        self.stop_all()
        self._sounds.clear()
