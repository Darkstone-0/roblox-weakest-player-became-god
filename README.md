# The Weakest Player Became God — Roblox Manhwa Video

A **3:38 HD (1280×720, 24 fps) cinematic Roblox Manhwa video** featuring realistic 3D Roblox GFX visuals, neural multi-character voiceovers (`edge-tts`), a custom synthesized stereo soundtrack and SFX mix, animated holographic System UI overlays, procedural VFX, and synced color-coded subtitles.

![Storyboard Preview](output/storyboard.jpg)

## Final Video

- **File:** [`output/the_weakest_player_became_god.mp4`](output/the_weakest_player_became_god.mp4)
- **Specs:** H.264 High (`yuv420p`), `1280×720`, `24 fps`, AAC Stereo `44.1 kHz`, `218.07s` (`3:38`), `faststart`

## Scenes

1. **Title Card & Scene 1** — Dungeon walk, mocking guild courtyard, MC's vow
2. **Scene 2 — The Betrayal** — Animated double iron dungeon gates slamming shut with sealing runes, Team Leader cold betrayal, heartbeat blackout
3. **Scene 3 — The System** — Obsidian floating-pillar chamber, unfolding blue holographic System UI (`INFINITE LEVELING`), stat bars
4. **Scene 4 — The Awakening** — Action montage (`LVL 01 → LVL 99`), sword slashes, speed lines, `+XP` popups, `LEVEL 100 UNLOCKED` transformation
5. **Scene 5 — The Return** — Electric-blue return aura, former teammates in shock, feathered blue energy pillar eruption
6. **Scene 6 — The Plot Twist** — Glitch tear, flashing crimson `CRITICAL SYSTEM ALERT`, hooded crimson-eyed villain reveal, `TO BE CONTINUED...`
7. **End Screen** — Split blue/red lightning backdrop, `PART 2?` with animated vector flame, `SUBSCRIBE` CTA

## Project Files

- `generate_audio.py` — Generates all 23 neural voiceovers (`edge-tts` + FFmpeg DSP post-processing), synthesizes the dynamic soundtrack & SFX in NumPy, mixes `audio/master_audio.wav`, and outputs `manifest.json`
- `render_video.py` — Per-frame compositor (camera choreography, bloom/glow, lightning bolts, particles, dungeon gates, holographic System UI, vector flame, subtitles). Supports `--preview-only`
- `render_parallel.py` — 4-core parallel segment renderer + lossless FFmpeg concat/mux into the final MP4
- `manifest.json` — Exact timeline and synced caption metadata
- `assets/` — 4 realistic 3D Roblox GFX base renders (`1344×756`)

> Note: Regenerable intermediate WAV audio files (`audio/`) are excluded via `.gitignore`.

## Reproduce

```bash
pip install pillow numpy edge-tts
# Requires ffmpeg, ffprobe, and fonts-dejavu-core
python3 generate_audio.py
python3 render_parallel.py
```
