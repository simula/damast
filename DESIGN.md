# Design decisions

The general decisions behind how damast works, and why. When a decision is revised, its text below is updated to
the current state, and a line under **Revised** says what changed and why. Changes in general belong in the
commits, not here.

```
## <decision>
- **Decided:** <date>, <commit>
- **Why:** ...
- **Consequences:** ...
- **Revised:** <date>, <commit> - what changed and why
```

## Experiment data by reference

- **Decided:** 2026-12-01, 99293ec
- **What:** an experiment reads its data where it lies - e.g. the files of an `AISDataLake` - and records each
  file's path, size and SHA-256 (`Checksums`) instead of copying it.
- **Why:** AIS datasets are large; a copy per experiment would multiply them, and a reference with checksums
  is enough to repeat a run and to know whether its data changed.
- **Consequences:**
  - Checksums are taken and verified per file, before anything is read (`FileInput.check`); a changed file or
    mapping stops a rerun unless `verify=False`.
  - A cache of checksums (`Checksums(cache_file=...)`) avoids hashing unchanged files again.

## Reading a lake input

- **Decided:** 2026-12-01, 99293ec
- **What:** `AISLakeInput.load` reads the recorded files lazily, each as a `pl.scan_parquet` of its own by
  default; `AISLakeInput.FILES_PER_SCAN` lets one scan read up to that many files of a source - each source has
  its own column mapping - and schema. The scans are stacked, filtered by the selection and sorted by MMSI and
  time.
- **Why:**
  - One scan per file keeps the memory lowest. Measured on the test lake (3 sources, 9 days; a quarter of
    the vessels streamed to Parquet, without the sort): 6.8 GB peak with 1 file per scan, 7.4 GB with 2,
    8.4 GB with 4, 10.3 GB with 8 - about 0.5 GB per further file of a scan, unchanged by
    `POLARS_MAX_CONCURRENT_SCANS`, `POLARS_ROW_GROUP_PREFETCH_SIZE` or `POLARS_MAX_CONCURRENT_SCAN_BYTES`, and
    no faster. With the sort, which dominates a run's peak, 11.0 GB against 12.0 GB for all files of a source
    in one scan.
  - Many scans in one plan - 3 months of 3 sources are ~276 files - can exhaust polars' threads
    (`MAX_THREAD_COUNT`); polars also merges some per-file scans itself. Should it happen, `FILES_PER_SCAN`
    of 2 halves the scans for ~0.65 GB more.
  - Exactly the recorded files are read - a file list, not a glob or Hive partitions, which would also pick
    up files added later.
- **Consequences:**
  - The vessels an index found per file stay exact also in a scan of several files: they are filtered by
    all their vessels first - which reaches the scan, so row groups of other vessels are skipped in files
    sorted by MMSI - then each by its own, by a semi-join on the file.
  - The result stays lazy; the features are written streaming, one part of the vessels at a time.
  - Pushdown of a vessel filter needs the source's `timestamp_format` in the mapping: an inferred timestamp
    format keeps filters above the parse.
- **Revised:** 2026-12-08 - scans of several files of a source (`FILES_PER_SCAN`), kept at one file per scan
  by default after measuring their memory; the per-file vessels are kept by a semi-join.

## Specification and record of a run

- **Decided:** 2026-12-07, 4f1802b and eebe876
- **What:** a run writes `experiment.yaml` first - what it does, its input as a selection (sources, days,
  filter) - and `experiment-report.yaml` at its end - what it read (files, checksums), the environment, a
  protocol per stage and the results.
- **Why:** the specification can be written, edited and run again without the record's details; the record
  states exactly what one run read and found.
- **Consequences:** a rerun of the specification resolves the selection anew (new files of its days are read);
  a rerun of the report reads the recorded files, checked against their checksums.

## Repeatable evaluation windows

- **Decided:** 2026-12-08, 63606a7
- **What:** the windows an evaluation draws (`max_windows`) come from a generator of their own, seeded by the
  experiment's seed.
- **Why:** drawn from numpy's global generator, the test windows depended on how many random draws the
  training made before - on the models, their epochs and early stopping.
- **Consequences:** runs with the same seed and data are evaluated on the same windows; runs from before are
  not comparable window by window.

## Models without trainable weights

- **Decided:** 2026-12-08, 12839cc
- **What:** a model without trainable weights - e.g. dead reckoning with a fixed gain - is evaluated, not
  trained: its weights become its best checkpoint, its losses on the training and validation data a one-epoch
  history.
- **Why:** training cannot change it; its epochs only waited for early stopping.
- **Consequences:** comparisons that read a reference's history keep working.

## Fixed validation windows

- **Decided:** 2026-12-09
- **What:** a window task's training validates every epoch on the same windows: `validation_steps` batches of
  windows of the validation vessels, drawn once by the experiment's seed (`Experiment.validation_data`) and the
  same for every model. Other tasks keep drawn batches.
- **Why:** validation windows drawn anew each epoch made the validation loss vary by about ±8 % with the model
  unchanged (eX3 run 2026-12-08). Early stopping, the learning-rate schedule and the best checkpoint then
  followed the windows drawn, not the model.
- **Consequences:**
  - A change of the validation loss is a change of the model. Models of one run are compared on the same
    windows.
  - The windows are held in memory as arrays: `validation_steps × batch_size` windows (e.g. 50 × 64 windows of
    a few hundred floats are a few MB). `validation_steps=None` takes all windows of the validation vessels.
  - A classification validates on the windows' own class mix, no longer balanced by label.

## Segment breaks

- **Decided:** 2026-12-09
- **What:** a `TemporalForecastTask` can name a boolean column of rows no training or validation window may
  contain (`segment_breaks`), e.g. a position jump (`PositionJump`: an implied speed above `max_speed_kn` over at
  least `min_distance_km`). A break splits a vessel's rows like a gap longer than `max_gap`; the vessel's rows
  at its time belong to no window. The test is evaluated on all windows: the predictions mark the windows with a
  break (`spans_break`), and each model's result holds its metrics on the others (`without_breaks`).
- **Why:** the eX3 run's errors reach 310 km for dead reckoning: a wrong position or two vessels under one MMSI.
  In training such windows dominate a squared loss and teach nothing a model can learn. Left out of the test
  silently, they would hide how a model does on the data as it is.
- **Consequences:**
  - The break column is part of the task (and of `columns`), so it is kept in the features, recorded in the
    specification and used again by a rerun.
  - The test's headline metrics stay those of all windows, comparable with runs without breaks.
- **Revised:** 2026-12-09 - `VesselPositionJump`: the speed limit of the vessel's group (cargo 35, passenger 45,
  fishing 25, tug and service 20 kn, otherwise 55), after the speed screening of the EnvShip benchmark (Ma et al.,
  arXiv 2606.15240) - a jump of a slow vessel is caught below a limit for all vessels.

## Evaluation per turn and per vessel

- **Decided:** 2026-12-09
- **What:** with `course_features` (the course's sine and cosine), the test of a forecast of an east and north
  displacement also gives each model's metrics per stratum of the forecast's turn - the angle between the last
  course and the true displacement at the horizon: `straight` < 10°, `moderate` < 45°, `turning`
  (`Experiment.TURN_STRATA`); the predictions hold `turn_deg`. With `max_windows_per_group`, fixed windows - of
  the test, the evaluations and the validation - hold at most that many of a vessel, drawn by the seed.
- **Why:** the EnvShip benchmark (Ma et al., arXiv 2606.15240) found dead reckoning ahead of every learned model
  on straight windows and far behind on turning ones - an average over all windows hides where a correction helps
  and where it hurts. Windows drawn from all tiles at random came mostly from a few long tracks.
- **Consequences:**
  - The turn is computed from the truth: a stratum says how hard a window is, never an input of a model.
  - Both are off by default, so earlier specifications evaluate as before.

## Correction in the course frame

- **Decided:** 2026-12-09
- **What:** `DeadReckoningCorrected` and `DeadReckoningGroupHeads` can learn their correction along and across the
  last course (`correction_frame="course"`, `CourseFrame`), turned into east and north.
- **Why:** in east and north the same manoeuvre - e.g. a turn to starboard - is a different correction on every
  heading, which the model has to learn from the course's sine and cosine; forecasts in a frame turned by the
  heading (EnvShip) need not.
- **Consequences:** the default stays `"east_north"`: a trained model is rebuilt from its class and parameters
  and only its weights are loaded, so a default of `"course"` would change the forecasts of earlier runs
  silently. A window without a course (sine and cosine 0) gets no correction in the course frame.

## Look-ahead context

- **Decided:** 2026-12-09
- **What:** inputs of what lies ahead of a vessel (`KinematicsPipeline.context`, `CONTEXT_FEATURES`): rays across a
  cone of `opening_angle_deg` (45) along its course, as far as it gets in `look_ahead_s` (30 min, at most 20 km),
  marched over a `LandMask` - the distance to land on a grid per region, rasterised once from land polygons
  (`damast-maritime land-mask`) - give the time to the coast and the side with more room (`CoastLookAhead`); the
  nearest known anchorage in the cone pulls (`AnchorageAttraction`); both make a force across the course and a
  heuristic probability of a steering manoeuvre (`SteeringForce`).
- **Why:** dead reckoning fails where vessels turn, and the models saw only a vessel's own movement - not that the
  coast ahead forces a turn, nor that a vessel heads into an anchorage rather than away from the coast. EnvShip
  (Ma et al., arXiv 2606.15240) found coastline context to help most nearshore.
- **Consequences:**
  - The context is relative to the vessel - time, side, pull - never its position.
  - A ray steps as far as the distance to land allows (sphere tracing): a handful of lookups per ray, about 2 s per
    million rows; the arrays of one computation are bounded by `CHUNK_ROWS`.
  - It is approximate: land as the polygons resolve it (Natural Earth 10 m: about 0.5-1 km, fjords coarse), the
    east-west scale of a mask's mid latitude. A vessel on land in the mask - a port the raster does not resolve - gets
    no coast ahead; one outside every mask no coast known.
  - The land masks and the anchorages are data by reference: the elements record their SHA-256 as parameters, and
    one given is checked - a rerun refuses changed files.
  - The steering probability is a heuristic, checked against the turns of the test (`turn_deg`), not fitted.

## Judging features

- **Decided:** 2026-12-09
- **What:** what an input brings is measured, not assumed:
  - **Ablation by inputs:** runs differ only in the task's `features`, while the features keep the same columns
    (`TemporalForecastTask.carried_columns`). The features' key takes the columns as a set, so such runs share their
    features, and they are tested on the same windows.
  - **Paired comparison:** `PairedComparison` pairs two runs' errors window by window, and gives per stratum the gain
    with a paired bootstrap interval.
  - **Permutation importance:** `Experiment(importance_groups=...)` gives, per group of inputs, the relative increase
    of the test error with the group's inputs of each window replaced by those of another window.
  - **Noise floor:** `Experiment(training_seed=...)` reseeds the training alone. A rerun with another seed tells what
    difference is the noise of a training.
- **Why:** a run with all inputs cannot say which of them helped, and two runs differ by more than their inputs:
  - by the windows they are tested on, unless these are the same;
  - by the training's noise, which is no smaller than what one input may bring.
- **Consequences:**
  - Carried columns are also in the predictions (`last_<column>`), so an evaluation can tell windows apart by them,
    e.g. near the coast, without making them inputs.
  - The key of the features changed (columns sorted), so features stored before are computed once more.
  - The importance is reliance, not improvement:
    - groups that carry the same information share it;
    - a group the model relies on may forecast no better than a model without it.

    Only the ablation answers whether a group improves the forecast.
  - The importance predicts each batch as it is and permuted, so that both errors are of the same inputs. Two passes
    over the windows need not give identical inputs: rows of a vessel at the same time are resampled in either order.
  - Groups that dead reckoning reads inside a model (speed, course) are not permuted: shuffling them breaks the
    reference, not a learned reliance.
