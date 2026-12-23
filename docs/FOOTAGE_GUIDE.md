# Demo footage guide

A shot list for capturing real, crisp demo footage of PocketTLA. Everything
shown must be a real run - no staged or edited outputs.

## Capture settings (GitHub-friendly)

- Resolution: record at 1920x1080, export at 960 px wide (the GIF helper does this).
- Frame rate: 10 fps is enough for terminal/UI footage and keeps the GIF small.
- Clip length: 15-30 s per shot; one idea per clip.
- Font size: terminal >= 16 pt, browser zoom >= 125% so code is readable after scaling.
- Theme: pick one (light or dark) and keep it consistent across all shots.
- Hide secrets: blur or close the HF token panel before recording.
- Clean up: close unrelated tabs/windows, use a neutral prompt.

## Shot list

### Shot 1 - Side A vs Side B in the comparison app

- Open the comparison app with the same TLA+ prompt in both panes.
- Side A: base text-only model. Side B: SFT + GRPO adapter.
- Scroll slowly through both completions; highlight the `MODULE` header,
  the `Init`/`Next` definitions and the `.cfg` invariants in Side B.
- Target: 20-25 s.

### Shot 2 - SANY / TLC verification output

- Run the verifier on an unverified base output, then on a fine-tuned output
  (same prompt), e.g.:
  - `java -cp tla2tools.jar tla2sany.SANY Spec.tla`
  - `java -cp tla2tools.jar tlc2.TLC -config Spec.cfg Spec.tla`
- Show the parse result and the TLC verdict for both, without editing the output.
- Target: 20-30 s.

### Shot 3 - CLI quickstart and local server

- Show `llama-server.exe` starting on port 8080 (fallback 8082 if busy).
- Run one prompt through the CLI and show the streamed answer.
- Keep the startup log line visible ("server listening on ...").
- Target: 15-20 s.

## Suggested demo prompts

No recorded prompt logs (`*.jsonl`) are part of this repository, so these are
**suggested** demo prompts, not benchmark inputs:

1. "Specify mutual exclusion for two processes sharing one critical section.
   Provide a TLA+ module with `TypeOK` and `MutualExclusion` invariants and a
   matching `.cfg`."
2. "Model a bounded producer-consumer queue in TLA+. Include an invariant
   that the queue never holds more items than its capacity, and a `.cfg` that
   checks it."
3. "Write a TLA+ specification of two-phase commit with `TypeOK` and a
   consistency invariant, plus the TLC configuration."

## From raw recording to README asset

1. Drop the raw file (e.g. `shot1.mp4`) into `assets/demo/raw/` (git-ignored).
2. Run:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/convert_footage.ps1
   ```

3. The script writes a compressed GIF (960 px wide, 10 fps) and an MP4
   (H.264, `yuv420p`, faststart) into `assets/demo/`, and warns if the GIF
   exceeds 10 MB.
