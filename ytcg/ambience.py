"""Procedural dark-cinematic sound bed for story Shorts (numpy only, no samples, so nothing to license).

Every video gets its own bed, seeded by its title:
- a low drone (detuned sines with slow swells) under the whole story,
- wind (brown noise, low-passed, rising and falling),
- a faint high shimmer that drifts in and out,
- a sub "boom" on the hook, a riser into the reveal (second-to-last scene) and a boom when it lands,
- a soft whoosh into every cut (storytelling pace: the ear feels each new shot).
Styles: "dark" (mystery), "epic" (war drums, mythology), "space" (wide drone and shimmer, little wind).
"""
import hashlib

import numpy as np
import soundfile as sf

SR = 48000


def _band(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Brick-wall band-pass in the frequency domain (good enough for noise beds)."""
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    spec[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(spec, len(x))


def _norm(x: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(x)) or 1.0
    return x / peak


def _lfo(t: np.ndarray, rate: float, phase: float, depth: float) -> np.ndarray:
    return 1 - depth + depth * 0.5 * (1 + np.sin(2 * np.pi * rate * t + phase))


def _boom(n: int, rng: np.random.Generator) -> np.ndarray:
    """Cinematic sub hit: a 75 -> 32 Hz sine sweep plus a short low noise thump, ~2.5 s tail."""
    t = np.arange(n) / SR
    freq = 32 + 43 * np.exp(-t * 6)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t * 1.6)
    thump = _band(rng.standard_normal(n), 30, 180) * np.exp(-t * 14)
    return np.tanh(1.6 * (0.9 * body + 0.6 * _norm(thump)))


def _riser(n: int, rng: np.random.Generator) -> np.ndarray:
    """Noise swell that rises in pitch and volume, cut dead at the end (the boom takes over)."""
    t = np.linspace(0, 1, n)
    noise = rng.standard_normal(n)
    out = np.zeros(n)
    steps = 12  # sweep the band upward in slices
    for i in range(steps):
        a, b = i * n // steps, (i + 1) * n // steps
        lo = 200 * 2 ** (i * 4 / steps)
        out[a:b] = _band(noise, lo, lo * 3)[a:b]
    return _norm(out) * t ** 2.2


def _whoosh(n: int, rng: np.random.Generator) -> np.ndarray:
    """Air whoosh: noise swept up then down through a band, swelling into the cut and dying just after it."""
    noise = rng.standard_normal(n)
    out = np.zeros(n)
    steps = 10
    for i in range(steps):
        a, b = i * n // steps, (i + 1) * n // steps
        k = i / (steps - 1)
        lo = 300 + 2200 * np.sin(np.pi * k)
        out[a:b] = _band(noise, lo, lo * 2.2)[a:b]
    t = np.linspace(0, 1, n)
    env = np.where(t < 0.7, (t / 0.7) ** 2, np.exp(-(t - 0.7) * 14))
    return _norm(out) * env


def _taiko(n: int, rng: np.random.Generator, pitch: float = 1.0) -> np.ndarray:
    """Big war drum: a fast 120 -> 50 Hz body sweep, a skin slap and a short room tail."""
    t = np.arange(n) / SR
    freq = (50 + 70 * np.exp(-t * 28)) * pitch
    body = np.sin(2 * np.pi * np.cumsum(freq) / SR) * np.exp(-t * 7)
    slap = _band(rng.standard_normal(n), 300, 2500) * np.exp(-t * 60)
    return np.tanh(2.2 * (body + 0.35 * _norm(slap)))


def _drums(durations: list[float], n: int, rng: np.random.Generator) -> np.ndarray:
    """Epic percussion that builds: sparse at the hook, a driving pattern toward the twist, a breath of silence
    right before the reveal (the boom lands there), then a calm heartbeat under the ending."""
    out = np.zeros(n)
    bpm = rng.choice([78, 84, 90])
    beat = 60 / bpm
    starts = np.cumsum([0.0, *durations[:-1]])
    total = float(sum(durations))
    reveal = float(starts[-2]) if len(durations) >= 3 else total
    hit = _taiko(int(1.2 * SR), rng)
    hi = _taiko(int(0.8 * SR), rng, pitch=1.6)
    t = 0.0
    while t < total:
        bar_pos = round(t / beat) % 8
        build = min(1.0, t / max(1.0, reveal))                       # 0 at the hook -> 1 at the reveal
        if reveal - 1.2 <= t < reveal:                               # silence just before the twist
            t += beat / 2
            continue
        after = t >= reveal
        pattern = {0: 1.0, 4: 0.8} if after else (
            {0: 1.0, 3: 0.55, 4: 0.85, 6: 0.6, 7: 0.7} if build > 0.55 else {0: 1.0, 4: 0.7})
        if bar_pos in pattern:
            a = int(t * SR)
            seg = (hit if bar_pos in (0, 4) else hi)[: n - a]
            out[a:a + len(seg)] += seg * pattern[bar_pos] * (0.35 if after else 0.55 + 0.45 * build)
        if not after and build > 0.75 and bar_pos == 7:             # "da-da" pickup into the next bar
            for k in (0.25, 0.5):
                a = int((t + beat * k) * SR)
                if a < n:
                    seg = hi[: n - a]
                    out[a:a + len(seg)] += 0.45 * seg
        t += beat / 2
    return out


def make_bed(durations: list[float], out_wav, seed_text: str = "", style: str = "dark",
             cuts: list[float] | None = None) -> None:
    total = sum(durations) + 1.5
    n = int(total * SR)
    t = np.arange(n) / SR
    seed = int(hashlib.md5(seed_text.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    root = rng.choice([41.2, 43.65, 46.25, 49.0, 55.0])  # E1..A1: felt more than heard
    drone = np.zeros(n)
    for mult, amp in ((1, 1.0), (1.5, 0.45), (2, 0.35), (2.997, 0.12)):  # root, fifth, octave, slightly sour
        detune = 1 + rng.uniform(-0.003, 0.003)
        drone += amp * np.sin(2 * np.pi * root * mult * detune * t + rng.uniform(0, 6.28))
    drone = np.tanh(1.3 * drone / 1.9) * _lfo(t, rng.uniform(0.05, 0.11), rng.uniform(0, 6.28), 0.45)

    wind = _norm(_band(rng.standard_normal(n), 60, 900))
    wind = _norm(_band(np.cumsum(wind), 40, 700))  # brown-ish: integrated noise, band-limited (no drift)
    wind *= _lfo(t, rng.uniform(0.07, 0.16), rng.uniform(0, 6.28), 0.7)

    shimmer = np.zeros(n)
    for f0 in (root * 16, root * 24.02):
        vib = 1 + 0.004 * np.sin(2 * np.pi * 5.2 * t)
        shimmer += np.sin(2 * np.pi * f0 * vib * t)
    shimmer *= _lfo(t, rng.uniform(0.03, 0.06), rng.uniform(0, 6.28), 1.0) ** 3

    bed = 0.55 * drone + 0.30 * wind + 0.05 * shimmer
    if style == "epic":  # mythology: war drums over a lower, quieter drone
        bed = 0.35 * drone + 0.12 * wind + 0.05 * shimmer + 0.9 * _drums(durations, n, rng)
    elif style == "space":  # vast and calm: drone and shimmer up front, almost no wind
        bed = 0.55 * drone + 0.06 * wind + 0.16 * shimmer

    starts = np.cumsum([0.0, *durations[:-1]])
    hits = [0.0]
    if len(durations) >= 3:
        reveal = float(starts[-2])  # the second-to-last scene is where the twist usually lands
        rise = min(2.5, max(1.0, durations[-3] * 0.8))
        a = max(0, int((reveal - rise) * SR))
        seg = _riser(int(reveal * SR) - a, rng)
        bed[a:a + len(seg)] += 0.55 * seg
        hits.append(reveal)
    for h in hits:
        a = int(h * SR)
        seg = _boom(min(int(2.8 * SR), n - a), rng)
        bed[a:a + len(seg)] += 0.95 * seg

    for c in cuts or []:
        wlen = int(0.42 * SR)
        a = max(0, int((c - 0.3) * SR))  # peaks just after the cut
        seg = _whoosh(wlen, rng)[: n - a]
        bed[a:a + len(seg)] += 0.22 * seg

    fade = int(1.2 * SR)
    bed[:int(0.02 * SR)] *= np.linspace(0, 1, int(0.02 * SR))
    bed[-fade:] *= np.linspace(1, 0, fade)
    bed = 0.89 * _norm(bed)
    stereo = np.stack([bed, np.roll(bed, int(0.011 * SR))], axis=1)  # tiny Haas offset = wide, not mono
    sf.write(str(out_wav), stereo.astype(np.float32), SR)
