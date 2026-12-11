"""
GOAL-E 8-bit Retro Audio Engine

Generates chiptune-style sound effects and background music
using pure Python (numpy + wave). No external audio files needed.

Plays audio through USB speaker via pygame mixer.
"""

import numpy as np
import wave
import struct
import os
import tempfile

SAMPLE_RATE = 22050
TEMP_DIR = tempfile.mkdtemp(prefix="goale_audio_")


def _save_wav(filename, samples):
    """Save numpy float array as 16-bit WAV."""
    path = os.path.join(TEMP_DIR, filename)
    data = (samples * 32767).astype(np.int16)
    with wave.open(path, 'w') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(data.tobytes())
    return path


def _square_wave(freq, duration, volume=0.3):
    """Generate a square wave (classic 8-bit sound)."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    return volume * np.sign(np.sin(2 * np.pi * freq * t))


def _triangle_wave(freq, duration, volume=0.3):
    """Generate a triangle wave."""
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)
    return volume * (2 * np.abs(2 * (t * freq - np.floor(t * freq + 0.5))) - 1)


def _noise(duration, volume=0.1):
    """Generate white noise (for percussion)."""
    n = int(SAMPLE_RATE * duration)
    return volume * np.random.uniform(-1, 1, n)


def _envelope(samples, attack=0.01, decay=0.05, sustain=0.7, release=0.1):
    """Apply ADSR envelope to samples."""
    n = len(samples)
    env = np.ones(n)
    a = int(attack * SAMPLE_RATE)
    d = int(decay * SAMPLE_RATE)
    r = int(release * SAMPLE_RATE)
    if a > 0:
        env[:a] = np.linspace(0, 1, a)
    if d > 0 and a + d < n:
        env[a:a+d] = np.linspace(1, sustain, d)
    if a + d < n - r:
        env[a+d:n-r] = sustain
    if r > 0:
        env[n-r:] = np.linspace(sustain, 0, r)
    return samples * env


def _concat(*parts):
    """Concatenate audio parts."""
    return np.concatenate(parts)


def _mix(*parts):
    """Mix audio parts (must be same length). Pad shorter ones."""
    max_len = max(len(p) for p in parts)
    result = np.zeros(max_len)
    for p in parts:
        padded = np.zeros(max_len)
        padded[:len(p)] = p
        result += padded
    return np.clip(result, -1, 1)


def generate_idle_music():
    """Generate a looping tron/arcade idle theme (~8 seconds)."""
    bpm = 120
    beat = 60.0 / bpm
    half = beat / 2
    quarter = beat / 4

    # Bass line — deep square wave pattern
    bass_notes = [65, 65, 82, 82, 98, 98, 82, 82,
                  73, 73, 87, 87, 98, 98, 110, 110]
    bass = _concat(*[_envelope(_square_wave(f, half, 0.2), release=0.05)
                      for f in bass_notes])

    # Lead melody — triangle wave, tron-style arpeggios
    lead_notes = [
        (262, half), (330, half), (392, half), (523, half),
        (392, half), (330, half), (262, beat),
        (294, half), (349, half), (440, half), (523, half),
        (440, half), (349, half), (294, beat),
    ]
    lead = _concat(*[_envelope(_triangle_wave(f, d, 0.25), release=0.03)
                      for f, d in lead_notes])

    # Hi-hat pattern — noise clicks
    hh = _concat(*[_concat(_envelope(_noise(quarter * 0.3, 0.08), attack=0.001,
                   decay=0.02, sustain=0.0, release=0.01),
                   np.zeros(int(SAMPLE_RATE * quarter * 0.7)))
                   for _ in range(32)])

    max_len = max(len(bass), len(lead), len(hh))
    result = _mix(
        np.pad(bass, (0, max(0, max_len - len(bass)))),
        np.pad(lead, (0, max(0, max_len - len(lead)))),
        np.pad(hh, (0, max(0, max_len - len(hh))))
    )

    return _save_wav("idle_music.wav", result)


def generate_gameplay_music():
    """Generate faster-paced gameplay loop (~6 seconds)."""
    bpm = 160
    beat = 60.0 / bpm
    half = beat / 2
    quarter = beat / 4

    # Driving bass
    bass_pattern = [98, 98, 98, 131, 98, 98, 147, 131,
                    110, 110, 110, 147, 110, 110, 165, 147,
                    131, 131, 131, 165, 131, 131, 196, 165,
                    110, 110, 110, 147, 110, 110, 98, 82]
    bass = _concat(*[_envelope(_square_wave(f, quarter, 0.2),
                      attack=0.005, decay=0.02, sustain=0.6, release=0.01)
                      for f in bass_pattern])

    # Rapid arpeggio lead
    arp_notes = [523, 659, 784, 659, 523, 659, 784, 1047,
                 587, 698, 880, 698, 587, 698, 880, 1175,
                 659, 784, 1047, 784, 659, 784, 1047, 1319,
                 587, 698, 880, 698, 523, 659, 784, 523]
    lead = _concat(*[_envelope(_triangle_wave(f, quarter, 0.2),
                      attack=0.005, release=0.02)
                      for f in arp_notes])

    # Kick-hat pattern
    kick_hat = []
    for i in range(32):
        if i % 4 == 0:
            kick_hat.append(_envelope(_square_wave(55, quarter * 0.5, 0.3),
                            attack=0.001, decay=0.05, sustain=0.0, release=0.01))
            kick_hat.append(np.zeros(int(SAMPLE_RATE * quarter * 0.5)))
        elif i % 2 == 0:
            kick_hat.append(_envelope(_noise(quarter * 0.3, 0.1),
                            attack=0.001, decay=0.02, sustain=0.0, release=0.01))
            kick_hat.append(np.zeros(int(SAMPLE_RATE * quarter * 0.7)))
        else:
            kick_hat.append(np.zeros(int(SAMPLE_RATE * quarter)))
    perc = _concat(*kick_hat)

    max_len = max(len(bass), len(lead), len(perc))
    result = _mix(
        np.pad(bass, (0, max(0, max_len - len(bass)))),
        np.pad(lead, (0, max(0, max_len - len(lead)))),
        np.pad(perc, (0, max(0, max_len - len(perc))))
    )

    return _save_wav("gameplay_music.wav", result)


def _generate_voice(text, filename, speed=100, pitch=1, voice="en+m3"):
    """Generate an arcade announcer voice using espeak.

    Uses deep male voice with low pitch for that Mortal Kombat / Street Fighter feel.
    Returns numpy samples or None if espeak not available.
    """
    import subprocess
    path = os.path.join(TEMP_DIR, filename)
    try:
        subprocess.run(
            ["espeak", "-v", voice, "-s", str(speed), "-p", str(pitch),
             "-a", "200", "-w", path, text],
            check=True, capture_output=True, timeout=5
        )
        # Read back and resample to our sample rate
        with wave.open(path, 'r') as f:
            raw = f.readframes(f.getnframes())
            sr = f.getframerate()
            ch = f.getnchannels()
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32767.0
        if ch > 1:
            samples = samples[::ch]
        # Resample to SAMPLE_RATE
        if sr != SAMPLE_RATE:
            indices = np.linspace(0, len(samples) - 1, int(len(samples) * SAMPLE_RATE / sr))
            samples = np.interp(indices, np.arange(len(samples)), samples)
        # Add some grit — subtle distortion for that arcade cabinet feel
        samples = np.clip(samples * 1.5, -1, 1)
        # Layer with a pitch-shifted copy for depth
        shift = np.zeros_like(samples)
        step = 0.85  # lower pitch layer
        idx = np.arange(0, len(samples) * step, step).astype(int)
        idx = idx[idx < len(samples)]
        shift[:len(idx)] = samples[idx] * 0.4
        samples = np.clip(samples + shift, -1, 1)
        return samples
    except Exception:
        return None


def generate_goal_sfx():
    """Generate a goal celebration: chiptune arpeggio + voice shouting GOAL!"""
    # Rising arpeggio with fanfare feel
    notes = [
        (523, 0.1), (659, 0.1), (784, 0.1), (1047, 0.2),
        (784, 0.05), (1047, 0.05), (1319, 0.3),
        (1047, 0.1), (1319, 0.1), (1568, 0.4),
    ]
    sfx = _concat(*[_envelope(_square_wave(f, d, 0.3), release=0.02)
                     for f, d in notes])

    # Arcade announcer voice — deep, booming "GOAL!"
    voice = _generate_voice("GOAL!", "goal_voice.wav", speed=80, pitch=1)
    if voice is not None:
        sfx = _mix(sfx, voice * 0.9)

    return _save_wav("goal.wav", sfx)


def generate_win_sfx():
    """Generate a victory fanfare with announcer (~2 seconds)."""
    notes = [
        (523, 0.15), (523, 0.15), (523, 0.15), (523, 0.3),
        (415, 0.3), (466, 0.3),
        (523, 0.2), (466, 0.1), (523, 0.6),
    ]
    sfx = _concat(*[_envelope(_square_wave(f, d, 0.35), release=0.03)
                     for f, d in notes])
    harmony = [
        (262, 0.15), (262, 0.15), (262, 0.15), (262, 0.3),
        (208, 0.3), (233, 0.3),
        (262, 0.2), (233, 0.1), (262, 0.6),
    ]
    harm = _concat(*[_envelope(_triangle_wave(f, d, 0.2), release=0.03)
                      for f, d in harmony])
    music = _mix(sfx, harm)

    voice = _generate_voice("YOU WIN!", "win_voice.wav", speed=90, pitch=5)
    if voice is not None:
        music = _mix(music, voice * 0.85)

    return _save_wav("win.wav", music)


def generate_lose_sfx():
    """Generate a defeat sound with announcer (~1.5 seconds)."""
    notes = [
        (392, 0.3), (349, 0.3), (330, 0.3), (262, 0.6),
    ]
    sfx = _concat(*[_envelope(_square_wave(f, d, 0.3),
                      decay=0.1, sustain=0.4, release=0.1)
                     for f, d in notes])

    voice = _generate_voice("YOU LOSE!", "lose_voice.wav", speed=80, pitch=1)
    if voice is not None:
        sfx = _mix(sfx, voice * 0.85)

    return _save_wav("lose.wav", sfx)


def generate_gameon_sfx():
    """Generate arcade 'GAME ON!' announcement for game start."""
    # Quick power-up arpeggio
    notes = [
        (262, 0.05), (330, 0.05), (392, 0.05), (523, 0.1),
        (659, 0.1), (784, 0.15),
    ]
    sfx = _concat(*[_envelope(_square_wave(f, d, 0.3), release=0.02)
                     for f, d in notes])

    voice = _generate_voice("GAME ON!", "fight_voice.wav", speed=90, pitch=1)
    if voice is not None:
        sfx = _mix(sfx, voice * 0.9)

    return _save_wav("fight.wav", sfx)


class AudioEngine:
    """Manages game audio playback via pygame mixer."""

    def __init__(self, device_name=None):
        import platform
        import pygame
        # Set SDL audio device to USB speaker if specified
        if device_name and platform.system() == "Linux":
            os.environ['SDL_AUDIODRIVER'] = 'alsa'
            os.environ['AUDIODEV'] = device_name
        pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=1, buffer=4096)
        self.pygame = pygame

        # Generate all audio
        print("Generating 8-bit audio...")
        self.idle_path = generate_idle_music()
        self.gameplay_path = generate_gameplay_music()
        self.goal_path = generate_goal_sfx()
        self.win_path = generate_win_sfx()
        self.lose_path = generate_lose_sfx()
        self.fight_path = generate_gameon_sfx()

        # Load as pygame sounds
        self.sfx_goal = pygame.mixer.Sound(self.goal_path)
        self.sfx_win = pygame.mixer.Sound(self.win_path)
        self.sfx_lose = pygame.mixer.Sound(self.lose_path)
        self.sfx_gameon = pygame.mixer.Sound(self.fight_path)
        print("Audio ready!")

    def play_idle_music(self):
        self.pygame.mixer.music.load(self.idle_path)
        self.pygame.mixer.music.play(-1)  # loop forever

    def play_gameplay_music(self):
        self.pygame.mixer.music.load(self.gameplay_path)
        self.pygame.mixer.music.play(-1)

    def play_gameon(self):
        self.sfx_gameon.play()

    def play_goal(self):
        self.sfx_goal.play()

    def play_win(self):
        self.pygame.mixer.music.stop()
        self.sfx_win.play()

    def play_lose(self):
        self.pygame.mixer.music.stop()
        self.sfx_lose.play()

    def stop(self):
        self.pygame.mixer.music.stop()

    def cleanup(self):
        self.pygame.mixer.quit()
        import shutil
        shutil.rmtree(TEMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    # Test: generate and play all sounds
    engine = AudioEngine(device_name="plughw:1,0")
    import time
    print("Playing idle music...")
    engine.play_idle_music()
    time.sleep(5)
    print("Playing gameplay music...")
    engine.play_gameplay_music()
    time.sleep(5)
    print("Goal!")
    engine.play_goal()
    time.sleep(2)
    print("Win!")
    engine.play_win()
    time.sleep(3)
    print("Lose!")
    engine.play_lose()
    time.sleep(2)
    engine.cleanup()
