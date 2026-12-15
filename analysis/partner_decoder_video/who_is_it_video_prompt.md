# Task: "Who is it?" — a live partner-decoder video for the RatCity talk

## Goal
Make a 1920×1080 video (about 60 s) for the closing slide of my 17 Dec talk. It shows
rat631's real arena footage on 2025-12-16 (09:55–10:50, the same window as
`results/trajectory_exports/rat631_20251216_094334_arena_0955-1050_light_50x_h264.mp4`).
At each encounter it shows which partner a decoder guesses from rat631's neurons, the
partner who was actually there, and a running score against the majority-class baseline.
It must explain itself to an audience that has just seen the decoding slide (LDA, shuffle
null, majority-class baseline) and the name-tag-cell example.

Honesty is the whole point of the video. Every guess shown must be an **out-of-fold**
prediction: the classifier must never have been trained on the encounter it is guessing.
Read `CLAUDE.md` first, especially the gotchas on majority-class baselines, add-one
permutation p-values, the event-file version (`HZ-DATA-007`), per-animal ephys windows,
holdout reservations, and APT pixel units.

## Work in plan mode first
Read the files below, then give me a short plan (files to add, functions, parameters, run
commands) and wait for my OK before writing code.

- `analysis/trajectory_exports/export_arena_video.py`: two-stage `prepare` / `render`, its
  cache format (`frames`, `tracks`, `nose`, `events`, `meta.palette`), themes (use `light`),
  `_open_writer`, frame extraction. **Reuse its prepare cache and drawing helpers; do not
  modify that script** beyond extracting a helper into a shared module if you must (tell me first).
- `analysis/event_decoding/_lda_decoding.py`: feature conventions, `event_aligned_rates`,
  shrinkage LDA in `run_time_resolved_population_decode`, `StratifiedKFold(shuffle=True,
  random_state=42)`. **Do not change this module, its splitters or its result-dict schema.**
- `analysis/event_decoding/decode_opponent_identity.py`: how labels are extracted
  (`extract_opponent_labels` with `ephys_time_range=ks.quality_ephys_window()`), and how
  quality cells are selected.
- `analysis/_common/_stats_utils.py`: `majority_class_baseline`, the add-one p-value form.
- `database/lab_notebook.py`: `LabNotebook.assert_not_held_out`.

## Part 1: out-of-fold predictions (compute and report BEFORE any rendering)
New file `analysis/trajectory_exports/partner_decoder.py` (pure functions, no plotting):

1. **Holdout:** call `LabNotebook().assert_not_held_out(...)` for animal 631, session
   `20251216_094334`. If it raises, stop and tell me.
2. **Data:** load through the standard path: `DataStorageManager`,
   `load_kilosort_data(dsm.get_kilosort_path())`, events, `DataSyncManager(dsm, dio_channel=1)`,
   `synchronize_with_ephys`.
   - Use only the canonical `20251216/20251216_behavior_event_df.csv`, and report its row count.
   - Use quality cells only (the same selection as `--use_quality_cells`).
3. **Labels:** `extract_opponent_labels(animal_of_interest='631', behavior_type='EC',
   min_events_per_class=10, ephys_time_range=ks.quality_ephys_window())`. Train on **all**
   such events in the recording block, not just the video window, so each fold has enough data.
4. **Features, fixed in advance (do not tune):** for each event, per-cell firing rate in three
   0.5-s bins over [0, 1.5] s after onset, concatenated (n_cells × 3 features), via
   `event_aligned_rates`.
5. **Model:** `StandardScaler` → `LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')`
   in a `Pipeline`, so scaling is fitted inside each fold.
   - Cross-validate with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
   - Use `cross_val_predict` for labels and `method='predict_proba'` for per-partner probabilities.
6. **Statistics:**
   - Overall out-of-fold accuracy and balanced accuracy.
   - Majority-class baseline (`majority_class_baseline`) and 1/n_classes.
   - A label-shuffle null (1000 shuffles; same folds and seed for every shuffle, so the
     comparison is paired).
   - A time-block null (shuffle labels only within 15-min blocks, 1000 shuffles), because
     partners are met at different times of day.
   - Use add-one p-values `(1 + k) / (n + 1)` for both nulls.
7. **Outputs:** save to `results/partner_decoder_video/`:
   - `oof_rat631_20251216_094334.pkl` with event times, true labels, predicted labels,
     probabilities, class order, fold index and all statistics;
   - `summary.json` with the parameters, event-file path and row count, n_cells, n_events
     per class, and every number above.
8. **Report to me and stop.** Print the overall accuracy vs the majority baseline and both
   p-values, plus the same numbers restricted to the 09:55–10:50 window (descriptive only).
   - **If the accuracy is not above the majority-class baseline, or the time-block p ≥ 0.05,
     stop and tell me. Do not change features, windows, classes or the model to get a better
     number.** I'll decide whether the video still makes sense.
   - Do not write to the lab notebook without asking me.

Tests: `tests/test_partner_decoder.py` on mock data, no share. It should check:
- the output shapes;
- that every prediction comes from a model whose training set excluded that event (for
  example, record each fold's train indices and assert the event is not among them);
- that a dataset with a planted label signal decodes above baseline and a shuffled one
  does not;
- the add-one p-value floor.

Run `python -m pytest tests/ -q -m "not slow"` and report the result.

## Part 2: the video (only after I approve the Part 1 numbers)
New script `analysis/trajectory_exports/export_partner_decoder_video.py` with
`--stage prepare|render|all`, `--preview I,J,...`, `--theme light|dark` (default light),
`--speed`, `--fps 30`, and `--out`. Read the existing arena prepare cache
(`arena_rat631_20251216_094334_0955-1050_50x_30fps.pkl`) plus the Part 1 pkl. Do not
re-read the share in render.

**Layout (1920×1080, light theme, Arial-like font, large text: nothing under ~18 px):**
- **Title bar:** "Who is it? Decoding the partner from rat631's neurons", and on the right
  the wall clock (HH:MM:SS) and "50× speed".
- **Left, about 60 % of the width: arena footage** (from the cache) with:
  - rat631's ring and short recent trail;
  - the other rats as small dots coloured by the cache's partner palette.
  - At each encounter, a line flashes from rat631 to the true partner, as in the slide-8 video.
- **Right, top: guess card for the most recent encounter**, held until the next one:
  - "Encounter 23 · 10:14:07";
  - "Neurons say: rat635" with a colour chip;
  - "Actually: rat635";
  - a large ✓ (green) or ✗ (red);
  - a horizontal bar chart of the out-of-fold probabilities for every partner, with the true
    partner outlined. The bars may ease in over a few frames.
- **Right, middle: running score** "Correct: 18 / 31 (58 %)", with a line chart of cumulative
  accuracy against encounter number and dashed horizontal lines labelled "majority-class
  baseline" and "chance (1/n)". No dual axes.
- **Right, bottom: compact log** of the last 6 guesses (time, guess, actual, ✓/✗), newest
  on top, so dense stretches stay readable at 50×.
- **Footer (small but legible), one line:** "Out-of-fold predictions: the decoder never saw
  the encounter it is guessing · shrinkage LDA on N quality units, 0–1.5 s after onset ·
  events: 20251216_behavior_event_df.csv (1141 rows)". Fill in the real numbers.
- **End card (last 4 s):** freeze on the final frame, dimmed, overlaid with:
  - whole-block accuracy vs the majority baseline;
  - label-shuffle p and time-block p;
  - n encounters;
  - one line of caveat: "Partners are met at different times of day; the time-block null
    controls for this."

**Rules:**
- Only show encounters that are in the decoder's class set and inside the video window.
  Skip events whose onset has no tracked frame within `EVENT_SNAP_S`, as the arena script
  does, and count how many were skipped.
- Use the same partner colours as the slide-8 video (the cache palette), so the two videos
  match.
- Positions stay in APT pixels; draw no scale bar.
- Write a preview first: `--preview 0,600,1400,1979` gives PNGs. Show them to me before the
  full render.
- After the full render, transcode to H.264 with ffmpeg
  (`-c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart`). Save it as
  `results/partner_decoder_video/who_is_it_rat631_0955-1050_light_50x_h264.mp4`, plus a
  poster PNG from about two thirds of the way through.

## Definition of done
- The Part 1 numbers were reported and approved before rendering.
- The tests pass.
- The preview PNGs were reviewed.
- The final MP4 is 1920×1080, 30 fps, about 60–70 s, and plays in PowerPoint (H.264,
  yuv420p).
- `summary.json` holds every number shown on screen, and the video's numbers match it exactly.
- Nothing under `config/` or `.gui_cache/` was modified; `_lda_decoding.py` and
  `export_arena_video.py` were not changed.
- Final message:
  - the commands to reproduce the video;
  - the output paths;
  - the key numbers;
  - anything you skipped or were unsure about.
- Do not commit; I'll review the diff.
