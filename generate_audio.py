import asyncio
import json
import os
import subprocess
import wave
import numpy as np
import edge_tts

BASE_DIR = "/home/antigravity/roblox_movie"
AUDIO_DIR = os.path.join(BASE_DIR, "audio")
os.makedirs(AUDIO_DIR, exist_ok=True)

SR = 44100

# Voice cast tailored for maximum Roblox Manhwa drama
VOICES = {
    "narrator":   {"voice": "en-US-ChristopherNeural", "rate": "-6%",  "pitch": "-5Hz"},
    "mc_weak":    {"voice": "en-US-AndrewNeural",      "rate": "-2%",  "pitch": "+1Hz"},
    "mc_awake":   {"voice": "en-US-AndrewNeural",      "rate": "-8%",  "pitch": "-4Hz"},
    "player1":    {"voice": "en-US-GuyNeural",         "rate": "+6%",  "pitch": "+3Hz"},
    "player2":    {"voice": "en-US-RogerNeural",       "rate": "+4%",  "pitch": "+2Hz"},
    "leader":     {"voice": "en-US-EricNeural",        "rate": "-4%",  "pitch": "-4Hz"},
    "system":     {"voice": "en-US-AriaNeural",        "rate": "+2%",  "pitch": "+2Hz"},
    "system_red": {"voice": "en-US-AriaNeural",        "rate": "+5%",  "pitch": "-6Hz"},
    "villain":    {"voice": "en-US-SteffanNeural",     "rate": "-16%", "pitch": "-16Hz"},
}

# Exact script lines in order (preserving every single word from the user's script)
LINES = [
    ("l01_narr",   "narrator",   "In a world where everyone had special powers, one boy was born with absolutely nothing."),
    ("l02_p1",     "player1",    "You're the weakest player here!"),
    ("l03_p2",     "player2",    "You don't deserve to be in our team!"),
    ("l04_mc",     "mc_weak",    "One day... I'll become stronger than all of you."),
    ("l05_leader", "leader",     "Hey, go ahead and check what's inside."),
    ("l06_mc",     "mc_weak",    "WAIT! WHAT ARE YOU DOING?!"),
    ("l07_leader", "leader",     "Sorry, but we don't need a weak player like you."),
    ("l08_mc",     "mc_weak",    "Where am I?"),
    ("l09_sys",    "system",     "Congratulations! You have been selected."),
    ("l10_sys",    "system",     "SPECIAL ABILITY UNLOCKED: INFINITE LEVELING."),
    ("l11_mc",     "mc_weak",    "Infinite... leveling?"),
    ("l12_sys",    "system",     "Your journey to becoming the strongest begins now."),
    ("l13_narr",   "narrator",   "Days passed. The weakest player was no longer weak. Every monster he defeated made him stronger."),
    ("l14_sys",    "system",     "LEVEL 100 UNLOCKED."),
    ("l15_mc",     "mc_awake",   "Now... it's time to return."),
    ("l16_p1",     "player1",    "Wait... isn't that the guy we abandoned?"),
    ("l17_leader", "leader",     "Impossible! How are you still alive?!"),
    ("l18_mc",     "mc_awake",   "You left me to die."),
    ("l19_mc",     "mc_awake",   "Now watch me rise."),
    ("l20_sys",    "system_red", "WARNING! UNKNOWN ENTITY DETECTED."),
    ("l21_mc",     "mc_awake",   "What?!"),
    ("l22_narr",   "narrator",   "But becoming the strongest player came with a price. Something far more powerful was watching him."),
    ("l23_vil",    "villain",    "So... the chosen one has finally awakened."),
]


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def get_duration(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path
    ]).decode().strip()
    return float(out)


async def generate_voices():
    print("Generating neural voiceovers...")
    durations = {}
    for line_id, role, text in LINES:
        cfg = VOICES[role]
        raw_mp3 = os.path.join(AUDIO_DIR, f"{line_id}_raw.mp3")
        final_wav = os.path.join(AUDIO_DIR, f"{line_id}.wav")

        if os.path.exists(final_wav) and os.path.getsize(final_wav) > 8000:
            dur = get_duration(final_wav)
            durations[line_id] = dur
            print(f"  {line_id} ({role:10s}) {dur:.2f}s [cached]")
            continue

        last_err = None
        for attempt in range(4):
            try:
                comm = edge_tts.Communicate(
                    text=text,
                    voice=cfg["voice"],
                    rate=cfg["rate"],
                    pitch=cfg["pitch"],
                )
                await comm.save(raw_mp3)
                break
            except Exception as exc:
                last_err = exc
                print(f"    retry {attempt+1} for {line_id}: {type(exc).__name__}")
                await asyncio.sleep(1.5 * (attempt + 1))
        else:
            raise last_err

        # Post-process per character role for cinematic polish
        if role == "system":
            af = "highpass=f=180,chorus=0.5:0.7:20|30:0.35|0.25:0.25|0.35:1.5|2.0,aecho=0.8:0.85:45|90:0.25|0.15,loudnorm=I=-15:TP=-1.5"
        elif role == "system_red":
            af = "highpass=f=150,chorus=0.6:0.8:18|35:0.45|0.3:0.3|0.5:2.0|2.5,aecho=0.8:0.88:55|110:0.35|0.2,loudnorm=I=-14:TP=-1.5"
        elif role == "villain":
            af = "asetrate=44100*0.84,aresample=44100,atempo=1.08,lowpass=f=4800,equalizer=f=110:t=q:w=1.2:g=6,aecho=0.8:0.9:85|170|260:0.42|0.28|0.15,loudnorm=I=-14:TP=-1.5"
        elif role == "narrator":
            af = "equalizer=f=120:t=q:w=1.0:g=3.5,equalizer=f=3200:t=q:w=1.2:g=2,acompressor=threshold=-18dB:ratio=3:attack=10:release=120,loudnorm=I=-15:TP=-1.5"
        elif role == "mc_awake":
            af = "equalizer=f=160:t=q:w=1.2:g=3,aecho=0.8:0.85:40:0.16,acompressor=threshold=-18dB:ratio=3:attack=8:release=100,loudnorm=I=-15:TP=-1.5"
        elif line_id == "l06_mc":
            af = "aecho=0.8:0.88:90|180:0.3|0.18,volume=1.1,loudnorm=I=-14:TP=-1.5"
        elif line_id == "l08_mc":
            af = "aecho=0.8:0.9:110|230:0.35|0.2,loudnorm=I=-15:TP=-1.5"
        else:
            af = "acompressor=threshold=-18dB:ratio=2.5:attack=10:release=100,loudnorm=I=-15:TP=-1.5"

        run([
            "ffmpeg", "-y", "-i", raw_mp3,
            "-ar", str(SR), "-ac", "2",
            "-af", af,
            final_wav
        ])
        os.remove(raw_mp3)
        dur = get_duration(final_wav)
        durations[line_id] = dur
        print(f"  {line_id} ({role:10s}) {dur:.2f}s | {text[:45]}...")
    return durations


# ============================================================
# PROCEDURAL CINEMATIC SFX & SCORE SYNTHESIS
# ============================================================

def env_ad(n, attack_s=0.01, decay_curve=3.0):
    t = np.linspace(0, 1, n, endpoint=False)
    att_n = max(1, int(attack_s * SR))
    e = np.exp(-decay_curve * t)
    if att_n < n:
        e[:att_n] *= np.linspace(0, 1, att_n)
    return e


def make_braam(dur=3.6, freq=48.99, amp=0.55):
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    sig = np.zeros_like(t)
    for mult, w in [(1.0, 0.55), (1.005, 0.3), (0.995, 0.3), (2.0, 0.25), (1.498, 0.18), (3.0, 0.12)]:
        sig += w * np.tanh(2.2 * np.sin(2 * np.pi * freq * mult * t))
    noise = np.random.uniform(-1, 1, len(t))
    # simple moving average lowpass
    k = 18
    low_noise = np.convolve(noise, np.ones(k) / k, mode="same")
    e = env_ad(len(t), attack_s=0.08, decay_curve=1.7)
    out = (sig * 0.65 + low_noise * 0.2) * e * amp
    return np.stack([out, out], axis=1)


def make_bass_hit(dur=1.8, f0=110.0, f1=34.0, amp=0.75):
    t = np.linspace(0, dur, int(SR * dur), endpoint=False)
    freq = f0 * np.exp(-t * np.log(f0 / f1) / (dur * 0.45))
    phase = 2 * np.pi * np.cumsum(freq) / SR
    sub = np.sin(phase)
    punch = np.tanh(2.8 * sub) * 0.45
    noise = np.random.uniform(-1, 1, len(t))
    k = 12
    n_lp = np.convolve(noise, np.ones(k) / k, mode="same") * env_ad(len(t), 0.004, 14.0) * 0.35
    out = (sub * 0.7 + punch * 0.3 + n_lp) * env_ad(len(t), 0.005, 3.2) * amp
    return np.stack([out, out], axis=1)


def make_gate_slam(dur=2.4):
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    # rumble scraping before impact
    base = make_bass_hit(dur, 95, 28, 0.85)[:, 0]
    # metallic ring overtones
    metal = np.zeros(n)
    for f, d, w in [(187, 3.5, 0.25), (311, 4.2, 0.22), (478, 5.0, 0.18), (693, 6.0, 0.12), (982, 7.5, 0.08)]:
        metal += w * np.sin(2 * np.pi * f * t) * np.exp(-d * t)
    noise = np.random.uniform(-1, 1, n)
    crack = np.convolve(noise, np.ones(4) / 4, mode="same") * env_ad(n, 0.002, 16.0) * 0.55
    left = np.clip((base + metal * 0.7 + crack * 0.9) * 0.85, -1, 1)
    right = np.clip((base + metal * 0.85 + np.roll(crack, 40) * 0.9) * 0.85, -1, 1)
    return np.stack([left, right], axis=1)


def make_system_chime(dur=1.6, urgent=False):
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    notes = [587.33, 880.0, 1174.66, 1760.0] if not urgent else [440.0, 415.3, 440.0, 311.13]
    out_l = np.zeros(n)
    out_r = np.zeros(n)
    step = 0.075 if not urgent else 0.11
    for i, f in enumerate(notes):
        start = int(i * step * SR)
        m = n - start
        if m <= 0:
            continue
        ts = np.linspace(0, m / SR, m, endpoint=False)
        tone = (np.sin(2 * np.pi * f * ts) + 0.35 * np.sin(4 * np.pi * f * ts)) * np.exp(-ts * (3.2 if not urgent else 5.5))
        tone *= np.minimum(1.0, ts / 0.006)
        pan = 0.35 + 0.3 * (i / max(1, len(notes) - 1))
        out_l[start:] += tone * (1 - pan * 0.5) * 0.32
        out_r[start:] += tone * (0.5 + pan * 0.5) * 0.32
    return np.stack([out_l, out_r], axis=1)


def make_warning_siren(dur=1.2):
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    freq = 680 + 260 * np.sin(2 * np.pi * 3.8 * t)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    sig = np.tanh(1.6 * np.sin(phase)) * 0.25
    env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, (dur - t) / 0.08)
    out = sig * env
    return np.stack([out, out], axis=1)


def make_sword_slash(dur=0.45):
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    noise = np.random.uniform(-1, 1, n)
    # swept bandpass feel via modulation
    sweep = np.sin(2 * np.pi * (2200 * np.exp(-t * 4.5) + 180) * t)
    raw = (noise * 0.65 + sweep * 0.35)
    k = 6
    filt = np.convolve(raw, np.ones(k) / k, mode="same")
    e = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.3
    out = filt * e * 0.65
    # stereo pan left->right
    pan = np.linspace(0.2, 0.9, n)
    return np.stack([out * (1.1 - pan * 0.7), out * (0.4 + pan * 0.7)], axis=1)


def make_level_ping(dur=0.5, pitch_mult=1.0):
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    f1 = 783.99 * pitch_mult
    f2 = 1174.66 * pitch_mult
    s = (np.sin(2 * np.pi * f1 * t) * np.exp(-t * 8) +
         0.7 * np.sin(2 * np.pi * f2 * np.maximum(0, t - 0.06)) * (t >= 0.06) * np.exp(-np.maximum(0, t - 0.06) * 7))
    out = s * 0.35
    return np.stack([out, out], axis=1)


def make_heartbeat(dur=0.85, amp=0.65):
    n = int(SR * dur)
    out = np.zeros(n)
    for offset, f0, v in [(0.0, 68, 1.0), (0.24, 58, 0.72)]:
        idx = int(offset * SR)
        m = min(n - idx, int(0.32 * SR))
        ts = np.linspace(0, m / SR, m, endpoint=False)
        freq = f0 * np.exp(-ts * 4.5)
        phase = 2 * np.pi * np.cumsum(freq) / SR
        out[idx:idx + m] += np.sin(phase) * env_ad(m, 0.008, 11.0) * v * amp
    return np.stack([out, out], axis=1)


def make_glitch(dur=0.8):
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    out = np.zeros(n)
    rng = np.random.default_rng(42)
    pos = 0
    while pos < n:
        chunk = int(rng.integers(300, 2400))
        end = min(n, pos + chunk)
        if rng.random() < 0.6:
            f = rng.uniform(90, 2400)
            out[pos:end] = np.sign(np.sin(2 * np.pi * f * t[pos:end])) * rng.uniform(0.15, 0.45)
        else:
            out[pos:end] = rng.uniform(-0.4, 0.4, end - pos)
        pos = end
    env = np.minimum(1.0, (dur - t) / 0.1)
    return np.stack([out * env * 0.55, np.roll(out, 250) * env * 0.55], axis=1)


def make_electric_surge(dur=3.5, amp=0.45):
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    # rising power hum + crackle
    freq = 65 + 190 * (t / dur) ** 1.4
    phase = 2 * np.pi * np.cumsum(freq) / SR
    hum = (np.sin(phase) + 0.5 * np.sin(phase * 2.01) + 0.25 * np.sin(phase * 3.0)) * 0.38
    rng = np.random.default_rng(7)
    crackle = rng.uniform(-1, 1, n)
    gate = (rng.random(n) > 0.96).astype(float)
    spark = np.convolve(crackle * gate, np.ones(14), mode="same") * 0.45
    env = np.minimum(1.0, t / 0.4) * np.minimum(1.0, (dur - t) / 0.3)
    out = np.clip((hum + spark) * env * amp, -1, 1)
    return np.stack([out, np.roll(out, 120)], axis=1)


def make_thunder(dur=3.2):
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False)
    rng = np.random.default_rng(19)
    noise = rng.uniform(-1, 1, n)
    k = 65
    rumble = np.convolve(noise, np.ones(k) / k, mode="same")
    crack = np.convolve(noise, np.ones(4) / 4, mode="same") * env_ad(n, 0.003, 12.0) * 0.8
    e = env_ad(n, 0.02, 1.8) * (0.7 + 0.3 * np.sin(2 * np.pi * 2.3 * t))
    out = np.clip((rumble * 1.9 * e + crack) * 0.65, -1, 1)
    return np.stack([out, np.roll(out, 450)], axis=1)


def make_music_bed(total_dur, sections):
    """Compose a dynamic evolving dark-fantasy / Solo Leveling synth-orchestral score."""
    n = int(SR * total_dur)
    t = np.linspace(0, total_dur, n, endpoint=False)
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)

    # Chord roots (D minor dark fantasy -> E minor power -> Bb/A tension)
    def add_pad(t0, t1, freqs, vol=0.09, bright=False):
        i0, i1 = max(0, int(t0 * SR)), min(n, int(t1 * SR))
        if i1 <= i0:
            return
        m = i1 - i0
        ts = np.linspace(0, m / SR, m, endpoint=False)
        fade = np.minimum(1.0, ts / 0.8) * np.minimum(1.0, (m / SR - ts) / 0.8)
        sl = np.zeros(m)
        sr = np.zeros(m)
        for idx, f in enumerate(freqs):
            det = 1.0035 if idx % 2 == 0 else 0.9965
            w1 = np.sin(2 * np.pi * f * ts)
            w2 = np.sin(2 * np.pi * f * det * ts)
            if bright:
                w1 += 0.35 * np.sin(4 * np.pi * f * ts) + 0.14 * np.sin(6 * np.pi * f * ts)
                w2 += 0.35 * np.sin(4 * np.pi * f * det * ts) + 0.14 * np.sin(6 * np.pi * f * det * ts)
            else:
                w1 += 0.18 * np.sin(4 * np.pi * f * ts)
                w2 += 0.18 * np.sin(4 * np.pi * f * det * ts)
            sl += w1 / len(freqs)
            sr += w2 / len(freqs)
        left[i0:i1] += (sl * fade * vol).astype(np.float32)
        right[i0:i1] += (sr * fade * vol).astype(np.float32)

    def add_pulse(t0, t1, bpm, root=73.42, vol=0.14):
        beat = 60.0 / bpm / 2.0  # 8th notes
        cur = t0
        step = 0
        pattern = [1.0, 1.0, 1.189, 1.0, 1.335, 1.0, 1.498, 1.189]
        while cur < t1:
            f = root * pattern[step % len(pattern)]
            dur = min(beat * 0.85, t1 - cur)
            i0 = int(cur * SR)
            m = int(dur * SR)
            if m > 10 and i0 + m < n:
                ts = np.linspace(0, m / SR, m, endpoint=False)
                env = np.exp(-ts * 11.0) * np.minimum(1.0, ts / 0.005)
                s = (np.tanh(2.4 * np.sin(2 * np.pi * f * ts)) * 0.65 +
                     0.35 * np.sin(2 * np.pi * f * 2 * ts)) * env * vol
                pan = 0.6 if step % 2 == 0 else 0.4
                left[i0:i0 + m] += (s * pan * 1.35).astype(np.float32)
                right[i0:i0 + m] += (s * (1 - pan) * 1.35).astype(np.float32)
            # Kick every 4th 8th-note (quarter note)
            if step % 2 == 0 and i0 + int(0.22 * SR) < n:
                mk = int(0.22 * SR)
                tk = np.linspace(0, 0.22, mk, endpoint=False)
                kf = 120 * np.exp(-tk * 16) + 38
                kp = 2 * np.pi * np.cumsum(kf) / SR
                kick = np.sin(kp) * np.exp(-tk * 12) * vol * 1.55
                left[i0:i0 + mk] += kick.astype(np.float32)
                right[i0:i0 + mk] += kick.astype(np.float32)
            cur += beat
            step += 1

    # Section-based dynamic scoring
    # Intro & Scene 1: moody dungeon Dm -> Bb -> Gm -> A
    s1_0, s1_1 = sections["intro_start"], sections["s2_start"]
    chords_s1 = [[73.42, 110.0, 146.83, 174.61], [58.27, 87.31, 116.54, 146.83],
                 [65.41, 98.0, 130.81, 155.56], [55.0, 82.41, 110.0, 138.59]]
    span = (s1_1 - s1_0) / len(chords_s1)
    for idx, ch in enumerate(chords_s1):
        add_pad(s1_0 + idx * span, s1_0 + (idx + 1) * span + 0.5, ch, vol=0.11, bright=False)

    # Scene 2: dark suspenseful low tension drone until blackout
    add_pad(sections["s2_start"], sections["s2_blackout"], [55.0, 82.41, 116.54], vol=0.115, bright=False)
    add_pulse(sections["s2_start"] + 2.0, sections["s2_blackout"] - 0.5, bpm=92, root=55.0, vol=0.065)

    # Scene 3: ethereal mystical blue System pads (crystalline Fmaj7 -> Dm9 -> Am -> G)
    s3_0, s3_1 = sections["s3_start"], sections["s4_start"]
    chords_s3 = [[87.31, 174.61, 220.0, 261.63, 329.63], [73.42, 146.83, 220.0, 261.63],
                 [110.0, 164.81, 220.0, 246.94], [98.0, 146.83, 196.0, 293.66]]
    span3 = (s3_1 - s3_0) / len(chords_s3)
    for idx, ch in enumerate(chords_s3):
        add_pad(s3_0 + idx * span3, s3_0 + (idx + 1) * span3 + 0.8, ch, vol=0.10, bright=True)

    # Scene 4: Epic rising battle anthem!
    s4_0, s4_1 = sections["s4_start"], sections["s5_start"]
    add_pad(s4_0, s4_1, [73.42, 146.83, 220.0, 261.63, 293.66], vol=0.13, bright=True)
    add_pulse(s4_0 + 2.2, sections["s4_transform"] - 0.6, bpm=128, root=73.42, vol=0.15)
    add_pad(sections["s4_transform"], s4_1, [110.0, 164.81, 220.0, 329.63, 440.0], vol=0.16, bright=True)

    # Scene 5: Heroic cold vengeance theme (slow heavy stomp + ominous brass)
    s5_0, s5_1 = sections["s5_start"], sections["s6_start"]
    add_pad(s5_0, s5_1, [65.41, 130.81, 155.56, 196.0], vol=0.14, bright=True)
    add_pulse(s5_0 + 2.0, s5_1 - 0.4, bpm=100, root=65.41, vol=0.10)

    # Scene 6: Apocalyptic crimson horror drone + rising dissonance
    s6_0, s6_1 = sections["s6_start"], sections["end_start"]
    add_pad(s6_0, s6_1, [48.99, 51.91, 98.0, 146.83], vol=0.135, bright=False)
    add_pulse(sections["s6_villain"], s6_1 - 1.0, bpm=86, root=48.99, vol=0.09)

    # End screen: bold heroic electric synth outro fading smoothly
    add_pad(sections["end_start"], total_dur, [73.42, 146.83, 220.0, 293.66, 349.23], vol=0.16, bright=True)
    add_pulse(sections["end_start"], total_dur - 1.8, bpm=122, root=73.42, vol=0.11)

    # Master fade out last 2 seconds
    fade_n = int(2.0 * SR)
    left[-fade_n:] *= np.linspace(1, 0, fade_n, dtype=np.float32)
    right[-fade_n:] *= np.linspace(1, 0, fade_n, dtype=np.float32)
    return np.stack([left, right], axis=1)


def read_wav(path):
    with wave.open(path, "rb") as wf:
        ch = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if ch == 1:
        return np.stack([data, data], axis=1)
    return data.reshape(-1, ch)[:, :2]


def write_wav(path, audio):
    audio = np.clip(audio, -0.98, 0.98)
    pcm = (audio * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def overlay(mix, clip, start_s, gain=1.0):
    i0 = int(start_s * SR)
    if i0 < 0:
        clip = clip[-i0:]
        i0 = 0
    if i0 >= len(mix):
        return
    m = min(len(clip), len(mix) - i0)
    mix[i0:i0 + m] += clip[:m] * gain


def build_timeline_and_mix(d):
    # Define every single shot in chronological order!
    shots = []
    t = 0.0

    def add_shot(sid, kind, dur, voice=None, voice_offset=0.25, caption_role=None, caption_text=None, extra=None):
        nonlocal t
        entry = {
            "id": sid,
            "kind": kind,
            "start": round(t, 3),
            "end": round(t + dur, 3),
            "dur": round(dur, 3),
            "voice": voice,
            "voice_start": round(t + voice_offset, 3) if voice else None,
            "caption_role": caption_role,
            "caption_text": caption_text,
            "extra": extra or {},
        }
        shots.append(entry)
        t += dur
        return entry

    sections = {}
    sections["intro_start"] = t
    # --- INTRO TITLE CARD (8.0s) ---
    add_shot("title_card", "title", 8.0)

    # --- SCENE 1: THE WEAKEST (26s+) ---
    sections["s1_start"] = t
    add_shot("s1_walk", "s1_walk", max(8.2, d["l01_narr"] + 2.2),
             voice="l01_narr", voice_offset=0.8,
             caption_role="NARRATOR",
             caption_text="In a world where everyone had special powers, one boy was born with absolutely nothing.")
    add_shot("s1_laugh_wide", "s1_laugh_wide", 3.6)
    add_shot("s1_p1_mock", "s1_p1", max(3.6, d["l02_p1"] + 1.0),
             voice="l02_p1", voice_offset=0.25,
             caption_role="PLAYER 1",
             caption_text="You're the weakest player here!")
    add_shot("s1_p2_mock", "s1_p2", max(3.8, d["l03_p2"] + 1.0),
             voice="l03_p2", voice_offset=0.25,
             caption_role="PLAYER 2",
             caption_text="You don't deserve to be in our team!")
    add_shot("s1_mc_vow", "s1_mc_vow", max(6.2, d["l04_mc"] + 1.8),
             voice="l04_mc", voice_offset=0.6,
             caption_role="MAIN CHARACTER",
             caption_text="One day... I'll become stronger than all of you.")

    # --- SCENE 2: THE BETRAYAL (30s+) ---
    sections["s2_start"] = t
    add_shot("s2_chapter", "chapter", 2.8, extra={"label": "SCENE 2", "title": "THE BETRAYAL", "color": "orange"})
    add_shot("s2_enter", "s2_enter", 4.5)
    add_shot("s2_leader_ask", "s2_leader", max(4.8, d["l05_leader"] + 1.4),
             voice="l05_leader", voice_offset=0.35,
             caption_role="TEAM LEADER",
             caption_text="Hey, go ahead and check what's inside.")
    add_shot("s2_walk_deep", "s2_walk_deep", 3.8)
    s_gate = add_shot("s2_gate_slam", "s2_gate_slam", max(4.2, d["l06_mc"] + 1.6),
                      voice="l06_mc", voice_offset=0.6,
                      caption_role="MAIN CHARACTER",
                      caption_text="WAIT! WHAT ARE YOU DOING?!")
    s_cold = add_shot("s2_leader_cold", "s2_leader_cold", max(5.2, d["l07_leader"] + 1.6),
                      voice="l07_leader", voice_offset=0.4,
                      caption_role="TEAM LEADER",
                      caption_text="Sorry, but we don't need a weak player like you.")
    s_blk = add_shot("s2_blackout", "blackout", 4.8)
    sections["s2_blackout"] = s_blk["start"]

    # --- SCENE 3: THE SYSTEM (36s+) ---
    sections["s3_start"] = t
    add_shot("s3_chapter", "chapter", 2.8, extra={"label": "SCENE 3", "title": "THE SYSTEM", "color": "blue"})
    add_shot("s3_wake", "s3_wake", max(6.5, d["l08_mc"] + 4.0),
             voice="l08_mc", voice_offset=2.6,
             caption_role="MAIN CHARACTER",
             caption_text="Where am I?")
    s_boot = add_shot("s3_sys_boot", "s3_sys_boot", 3.8)
    add_shot("s3_sys_msg1", "s3_sys_msg1", max(5.2, d["l09_sys"] + 1.6),
             voice="l09_sys", voice_offset=0.5,
             caption_role="SYSTEM",
             caption_text="Congratulations! You have been selected.")
    add_shot("s3_sys_msg2", "s3_sys_msg2", max(6.4, d["l10_sys"] + 2.0),
             voice="l10_sys", voice_offset=0.5,
             caption_role="SYSTEM",
             caption_text="SPECIAL ABILITY UNLOCKED: INFINITE LEVELING.")
    add_shot("s3_mc_shock", "s3_mc_shock", max(4.2, d["l11_mc"] + 1.5),
             voice="l11_mc", voice_offset=0.4,
             caption_role="MAIN CHARACTER",
             caption_text="Infinite... leveling?")
    add_shot("s3_sys_msg3", "s3_sys_msg3", max(5.8, d["l12_sys"] + 1.8),
             voice="l12_sys", voice_offset=0.4,
             caption_role="SYSTEM",
             caption_text="Your journey to becoming the strongest begins now.")

    # --- SCENE 4: THE AWAKENING (44s+) ---
    sections["s4_start"] = t
    add_shot("s4_chapter", "chapter", 2.8, extra={"label": "SCENE 4", "title": "THE AWAKENING", "color": "cyan"})
    add_shot("s4_narr", "s4_narr", max(9.0, d["l13_narr"] + 1.8),
             voice="l13_narr", voice_offset=0.4,
             caption_role="NARRATOR",
             caption_text="Days passed. The weakest player was no longer weak. Every monster he defeated made him stronger.")
    s_m1 = add_shot("s4_montage_1", "s4_montage", 5.0, extra={"phase": 1, "lvl_from": 1, "lvl_to": 24})
    s_m2 = add_shot("s4_montage_2", "s4_montage", 5.0, extra={"phase": 2, "lvl_from": 24, "lvl_to": 58})
    s_m3 = add_shot("s4_montage_3", "s4_montage", 5.0, extra={"phase": 3, "lvl_from": 58, "lvl_to": 99})
    s_m4 = add_shot("s4_charge",    "s4_charge",  3.5)
    s_tr = add_shot("s4_transform", "s4_transform", max(7.2, d["l14_sys"] + 4.0),
                    voice="l14_sys", voice_offset=1.8,
                    caption_role="SYSTEM",
                    caption_text="LEVEL 100 UNLOCKED.")
    sections["s4_transform"] = s_tr["start"]
    add_shot("s4_ready", "s4_ready", max(5.8, d["l15_mc"] + 2.2),
             voice="l15_mc", voice_offset=0.7,
             caption_role="MAIN CHARACTER",
             caption_text="Now... it's time to return.")

    # --- SCENE 5: THE RETURN (31s+) ---
    sections["s5_start"] = t
    add_shot("s5_chapter", "chapter", 2.8, extra={"label": "SCENE 5", "title": "THE RETURN", "color": "blue"})
    add_shot("s5_return_walk", "s5_return_walk", 5.8)
    add_shot("s5_p1_shock", "s5_p1_shock", max(4.6, d["l16_p1"] + 1.5),
             voice="l16_p1", voice_offset=0.35,
             caption_role="PLAYER 1",
             caption_text="Wait... isn't that the guy we abandoned?")
    add_shot("s5_leader_shock", "s5_leader_shock", max(5.2, d["l17_leader"] + 1.5),
             voice="l17_leader", voice_offset=0.35,
             caption_role="TEAM LEADER",
             caption_text="Impossible! How are you still alive?!")
    add_shot("s5_mc_cold", "s5_mc_cold", max(4.8, d["l18_mc"] + 1.8),
             voice="l18_mc", voice_offset=0.5,
             caption_role="MAIN CHARACTER",
             caption_text="You left me to die.")
    s_erupt = add_shot("s5_energy_erupt", "s5_energy_erupt", max(6.8, d["l19_mc"] + 3.8),
                       voice="l19_mc", voice_offset=1.0,
                       caption_role="MAIN CHARACTER",
                       caption_text="Now watch me rise.")

    # --- SCENE 6: THE PLOT TWIST (32s+) ---
    sections["s6_start"] = t
    s_gl = add_shot("s6_glitch", "s6_glitch", 2.8)
    s_warn = add_shot("s6_red_warning", "s6_red_warning", max(5.4, d["l20_sys"] + 1.8),
                      voice="l20_sys", voice_offset=0.5,
                      caption_role="SYSTEM",
                      caption_text="WARNING! UNKNOWN ENTITY DETECTED.")
    add_shot("s6_mc_panic", "s6_mc_panic", max(3.2, d["l21_mc"] + 1.4),
             voice="l21_mc", voice_offset=0.3,
             caption_role="MAIN CHARACTER",
             caption_text="What?!")
    s_tw = add_shot("s6_twist_narr", "s6_twist_narr", max(8.2, d["l22_narr"] + 1.8),
                    voice="l22_narr", voice_offset=0.5,
                    caption_role="NARRATOR",
                    caption_text="But becoming the strongest player came with a price. Something far more powerful was watching him.")
    s_vil = add_shot("s6_villain_reveal", "s6_villain_reveal", max(8.2, d["l23_vil"] + 3.2),
                     voice="l23_vil", voice_offset=1.1,
                     caption_role="VILLAIN",
                     caption_text="So... the chosen one has finally awakened.")
    sections["s6_villain"] = s_vil["start"]
    s_tbc = add_shot("s6_tbc", "s6_tbc", 4.2)

    # --- END SCREEN (10.0s) ---
    sections["end_start"] = t
    add_shot("end_card", "end_card", 10.0)

    total_dur = t
    print(f"\nTotal video runtime: {total_dur:.2f}s ({int(total_dur//60)}:{int(total_dur%60):02d})")

    # Build stereo master mix
    music = make_music_bed(total_dur, sections)
    sfx_bus = np.zeros_like(music)
    vox_bus = np.zeros_like(music)

    # Place all voices
    duck_mask = np.ones(len(music), dtype=np.float32)
    for s in shots:
        if s["voice"]:
            v_wav = read_wav(os.path.join(AUDIO_DIR, f"{s['voice']}.wav"))
            vs = s["voice_start"]
            overlay(vox_bus, v_wav, vs, gain=1.08)
            i0 = max(0, int((vs - 0.18) * SR))
            i1 = min(len(music), int((vs + len(v_wav) / SR + 0.25) * SR))
            duck_mask[i0:i1] = 0.42

    # Smooth ducking curve
    k_len = int(0.25 * SR)
    duck_smooth = np.convolve(duck_mask, np.ones(k_len) / k_len, mode="same").astype(np.float32)
    music[:, 0] *= duck_smooth
    music[:, 1] *= duck_smooth

    # Place dramatic SFX precisely synchronized to shot timestamps!
    braam = make_braam(4.2, 48.99, 0.58)
    bass_hit = make_bass_hit(1.9, 115, 32, 0.78)
    gate_slam = make_gate_slam(2.6)
    sys_chime = make_system_chime(1.8, urgent=False)
    red_chime = make_system_chime(1.4, urgent=True)
    siren = make_warning_siren(1.25)
    heartbeat = make_heartbeat(0.9, 0.7)
    glitch_sfx = make_glitch(0.85)
    surge = make_electric_surge(3.8, 0.52)
    thunder = make_thunder(3.4)

    overlay(sfx_bus, braam, 0.3, 0.9)
    overlay(sfx_bus, make_electric_surge(2.0, 0.3), 1.8, 0.7)

    # Chapter hits
    for s in shots:
        if s["kind"] == "chapter":
            col = s["extra"].get("color")
            if col in ("blue", "cyan"):
                overlay(sfx_bus, sys_chime, s["start"] + 0.05, 0.7)
                overlay(sfx_bus, make_bass_hit(1.3, 95, 36, 0.55), s["start"], 0.85)
            else:
                overlay(sfx_bus, bass_hit, s["start"], 0.88)

    # Scene 2 gate slam + blackout heartbeats
    overlay(sfx_bus, gate_slam, s_gate["start"] + 0.15, 0.95)
    overlay(sfx_bus, make_bass_hit(2.0, 80, 26, 0.85), s_cold["end"] - 0.1, 0.95)
    overlay(sfx_bus, heartbeat, s_blk["start"] + 1.0, 0.85)
    overlay(sfx_bus, heartbeat, s_blk["start"] + 2.35, 0.7)
    overlay(sfx_bus, heartbeat, s_blk["start"] + 3.65, 0.52)

    # Scene 3 system boot + notifications
    overlay(sfx_bus, sys_chime, s_boot["start"] + 0.2, 0.95)
    overlay(sfx_bus, make_electric_surge(2.5, 0.26), s_boot["start"] + 0.3, 0.7)
    for s in shots:
        if s["id"] in ("s3_sys_msg1", "s3_sys_msg2", "s3_sys_msg3"):
            overlay(sfx_bus, sys_chime, s["start"] + 0.08, 0.65)
        if s["id"] == "s3_sys_msg2":
            overlay(sfx_bus, make_level_ping(0.7, 1.25), s["start"] + 0.6, 0.85)

    # Scene 4 montage sword slashes, level pings, epic Level 100 drop!
    for m_idx, ms in enumerate([s_m1, s_m2, s_m3]):
        for k in range(5):
            off = 0.25 + k * 0.92
            overlay(sfx_bus, make_sword_slash(0.42), ms["start"] + off, 0.62)
            overlay(sfx_bus, make_level_ping(0.45, 0.85 + m_idx * 0.22 + k * 0.07), ms["start"] + off + 0.18, 0.42)
    overlay(sfx_bus, make_electric_surge(3.4, 0.5), s_m4["start"], 0.85)
    overlay(sfx_bus, braam, s_tr["start"] + 0.02, 1.0)
    overlay(sfx_bus, thunder, s_tr["start"] + 0.08, 0.72)
    overlay(sfx_bus, sys_chime, s_tr["start"] + 1.5, 0.9)

    # Scene 5 energy eruption
    overlay(sfx_bus, make_electric_surge(3.8, 0.58), s_erupt["start"] + 0.3, 0.9)
    overlay(sfx_bus, braam, s_erupt["start"] + 2.4, 0.85)
    overlay(sfx_bus, thunder, s_erupt["start"] + 2.5, 0.68)

    # Scene 6 glitch, warning sirens, thunder, villain reveal
    overlay(sfx_bus, glitch_sfx, s_gl["start"] + 0.1, 0.95)
    overlay(sfx_bus, glitch_sfx, s_gl["start"] + 1.2, 0.8)
    overlay(sfx_bus, red_chime, s_warn["start"], 0.9)
    overlay(sfx_bus, siren, s_warn["start"] + 0.2, 0.52)
    overlay(sfx_bus, siren, s_warn["start"] + 2.2, 0.45)
    overlay(sfx_bus, thunder, s_tw["start"] + 0.4, 0.78)
    overlay(sfx_bus, braam, s_vil["start"] + 0.05, 0.95)
    overlay(sfx_bus, heartbeat, s_vil["start"] + 2.0, 0.65)
    overlay(sfx_bus, heartbeat, s_vil["start"] + 4.4, 0.72)
    overlay(sfx_bus, make_bass_hit(2.4, 100, 28, 0.95), s_tbc["start"], 0.95)

    # End card impact
    overlay(sfx_bus, make_bass_hit(2.0, 120, 42, 0.75), sections["end_start"], 0.8)
    overlay(sfx_bus, sys_chime, sections["end_start"] + 0.6, 0.65)

    master = music * 0.9 + sfx_bus * 0.72 + vox_bus * 1.05
    peak = np.max(np.abs(master))
    if peak > 0.95:
        master = master * (0.94 / peak)

    master_path = os.path.join(AUDIO_DIR, "master_audio.wav")
    write_wav(master_path, master)
    print(f"Saved master audio: {master_path} (peak pre-norm={peak:.2f})")

    manifest = {
        "total_duration": round(total_dur, 3),
        "sections": {k: round(v, 3) for k, v in sections.items()},
        "shots": shots,
    }
    manifest_path = os.path.join(BASE_DIR, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest: {manifest_path}")


async def main():
    d = await generate_voices()
    build_timeline_and_mix(d)


if __name__ == "__main__":
    asyncio.run(main())
