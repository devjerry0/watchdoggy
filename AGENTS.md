# watchdoggy — agent guide

Raspberry Pi appliance ("Counter Watch") that watches a kitchen counter with a
camera, detects the dog via YOLO/NCNN on-CPU, and plays a deterrent sound
through a Bluetooth/USB speaker. Web dashboard for live view, watch-area,
catch log, and settings. Runs fully offline (nftables egress firewall); only a
sandboxed `trainer` user may reach the internet, for Modal cloud fine-tuning.

This file is the shared brain for all coding agents (Claude Code reads it via
the CLAUDE.md symlink; Codex reads it natively). Capture durable, non-obvious
learnings here (e.g. via /ce-compound). Keep entries terse; cite code paths.

## Ground rules

- **Public repo.** Never commit camera frames, snapshots, or anything from
  `events/`, `dataset-pull/`, or `training-runs/`. Never `git add -A` or
  `git add .` — stage files explicitly by name.
- Python is uv-managed: run things with `uv run doggy`, `uv run pytest tests/`.
  On the Pi, never plain `uv sync` — it removes out-of-band packages and the
  Pi's firewall blocks re-fetching (see docs/ and skills for the deploy flow).
- Package name is `doggy` (src/doggy); entry point `doggy = doggy.main:main`.
- Config split: `.env` is STRUCTURAL only (camera, ports, paths, TLS; the 19
  `Settings`-only fields). The 51 live tunables (`TunableSettings`) live in
  `settings.json` via `core/settings_store.py` (atomic write, first-boot
  migration from .env, `settings-changes.jsonl` audit log with client IP).
  Never add a tunable that reads `.env` at runtime; out-of-process readers
  (trainer daemon) read `settings.json` directly. Both files are appliance
  state: gitignored, snapshotted by `doggy-install-code`, excluded by
  `deploy-to-pi.sh`.
- Docs voice (user rule): plain sentences that say what a thing does. No em
  dashes, no "not X but Y" / "X, not Y" contrast framing, no "actually",
  no punchy slogan bullets.
- Architecture overview: ARCHITECTURE.md. Systemd units: systemd/.
  Training pipeline: scripts/train_kitchen_model.py.

## Learnings

<!-- Append dated entries below. Terse: what was non-obvious, why, code path. -->

- **2026-09-06 — Modal Volumes have a hard 500,000-inode (file count) cap;
  ENOSPC on mkdir means files, not bytes.** The Sep 1-6 outage: timed-out
  training runs each left a built dataset (~100k files) in their run dir,
  prune only ran on success, the cap hit, and every run died at
  `run_dir.mkdir` while the daemon re-queued one per 30-min tick (~$13
  burned, silent). Diagnose with a cloud-side `du -s --inodes` / `df -i`
  probe, not `du -h`. Guards now in `scripts/kitchen_training/hygiene.py`
  (start-of-run janitor + dataset strip + `.completed` markers + a
  ceiling-fit epoch cap — epochs are NEVER scaled down just because data
  grew, user-decided; the full schedule always runs, see 2026-10-11) and
  `scripts/trainer_daemon/queue.py` (per-kind failure
  backoff; one >4h failure arms it alone). Cleanup must run at the START
  of a run — a full volume prevents the success that end-of-run cleanup
  depends on.
- **2026-09-06 — Any auto-retried cloud job needs backoff + a visible
  failure streak from day one.** 260 identical failures cost real money
  before anyone noticed; the /training budget card now banners at 3
  consecutive failures (`cloud_failure_streak` in
  `src/doggy/web/routers/training.py`, threshold mirrored from
  `trainer_daemon.queue.BACKOFF_AFTER`). Credit refusals carry status
  `refused` so "no credits" never reads as "cloud broken".
- **2026-09-06 — The detector's NCNN threads sync per layer, so ~1 core of
  co-load costs ~25%+ FPS (2.2 -> 1.0-1.3 during trainer passes).**
  `doggy-trainer.service` runs at Nice=10 CPUWeight=20 (drop-in on the Pi +
  `scripts/setup-pi-trainer.sh`). If FPS "mysteriously" sags, check what
  else is on the cores before touching the model.
- **2026-09-09 — FPS on the Pi is inference-bound (~2.4 fps at imgsz 640);
  everything else is about not stealing from NCNN and not stalling the
  loop.** Fixed: catch-clip WebP encode ran inline on the detect thread
  (72 frames = 10-15s freeze, dashboard read "0.1 FPS" during Cooling
  down) -> worker thread (`reaction/clips.py`); MJPEG stream re-encoded the
  same frame 10x/s per viewer -> encode on `FrameBuffer.version` change;
  webcam decoded 30 fps for a 2-fps consumer -> `CAP_PROP_FPS` 10
  (`vision/camera.py`); dashboard shows `fps_avg` (EMA) not instantaneous
  1/dt. Profile with `py-spy record --rate 25 --format raw` on the main
  process (root via trainer venv), but NOTE py-spy counts threads parked in
  `epoll`/`Popen.wait` as active -- read real CPU from `top`. "Cooling
  down" on the dashboard = post-catch COOLDOWN state, not thermal (thermal
  shows "easing off" by the temperature). Next lever if more FPS is wanted:
  export imgsz 640 -> 480 (~1.7x), gate-judged.
- **2026-09-09 — At ~47k frames (~95k dir entries) any O(dataset) directory
  pass on a hot path is an FPS bug.** `SidecarIndex.snapshot()` re-stat'ed
  every entry per request (1-3s Pi CPU) and the training page polls it ->
  ~1 FPS whenever that page was open; `DatasetCapture` ran the cap prune
  (stat of every sample_*) on EVERY saved frame -> a dip every few minutes
  at idle. Now the index is EVENT-DRIVEN: writers call
  `index.upsert(stem)` after an in-place sidecar edit (one stat+parse); a
  directory-mtime change (capture/prune) triggers a names-only readdir
  that stats/parses only new names; the full re-stat runs once a DAY (or
  `invalidate()`). Prune runs once a day (`PRUNE_INTERVAL_SECONDS`), on its
  own thread since 2026-12-31.
  Rule: anything in the web process that edits a sidecar in place MUST
  `upsert(stem)` -- an in-place write does not move the dir mtime, and the
  daily net is the only other catch. The cold build + daily re-stat run on
  `SidecarIndex.start()`'s daemon thread at nice 15 (never on a request);
  heavy aggregate loops call `core.priority.lower_thread_priority(10)`
  first (Linux per-thread nice, sticks for the worker's life -- fine, the
  dashboard must never outrun the detector). Changed
  rows are noted and folded into one new list by the next reader. Tests build apps with
  `create_app(..., index_refresh=False)` (synchronous index); the index
  binds `threading.Thread` at import because test_api_serve fakes it to run
  serve()'s uvicorn threads inline. `api_frames` still walks all sidecars
  per call (~10-15% while the label page fetches, now at nice 10).
  Live view: `MjpegFanout` encodes each frame once for all viewers and caps
  concurrent streams at 4 (the oldest viewer is dropped for a new one).
- **2026-09-12 — "The model isn't catching" was the THRESHOLD, not the
  model.** `DOGGY_CONFIDENCE` had been slid to 0.95 (persisted in .env);
  real dogs score 0.6-0.9 through the NCNN export, so 1,745 sightings in 3
  days produced zero fires while the dashboard looked armed. Diagnose with
  the exam curve (`training-runs/<run>/local-gate.json`, or the report):
  deployed model @0.8 82/127, @0.9 30/127, @0.95 4/127. Guard:
  `MAX_ALARM_CONFIDENCE = 0.85` in `core/tunables.py` (422 on PATCH,
  slider max mirrors it). The user's operating point is **0.6**. When a
  catch-rate complaint arrives, check `.env` + `events.jsonl` confidences
  BEFORE blaming the model.
- **2026-09-12 — A cloud run that dies after export can be finished on the
  Mac for free.** `kitchen_ncnn_model/` + `train/` survive on the volume
  (`modal volume get`); rebuild the exam split locally from
  `build._split` (val stems as empty marker files under
  `run_dir/dataset/images/val`), pull only the human-labeled images
  (`rsync --files-from` of the `.labeled-index.json` stems, ~1.3k files
  not 57k), run `deploy_gate` + `robustness` (inference only, minutes on
  CPU/MPS), then stage via `doggy` sudo into `/home/trainer/staging_ncnn_model`
  and `doggy-install-model`. Script: the local_gate.py pattern in this
  session; the labeled index lives in `jobs/`, not `dataset/`, on the Pi.
  Write the job's `.result.json` overlay by hand (status done + summary) so
  the training card and the failure-streak/backoff see the success.
  **NEVER stage a bundle with `tar` from a Mac**: it ships AppleDouble
  `._model.ncnn.param` twins, NCNN's loader globs `*.param`, picks the
  junk first ("parse magic failed" -> `IndexError: list index out of
  range` in `inference_worker.init`), and every inference child dies at
  load -- the detector ran blind for 25 min on 2026-09-12 at "0.1 FPS".
  Use `rsync -a` / `scp -r` (they don't create `._` files) and, when the
  detector shows 0.1 FPS after a restart with IndexError in the journal,
  check `ls -a models/kitchen_ncnn_model` first. `doggy-install-model` now
  strips `._*` and refuses a bundle without exactly one .param + one .bin.
- **2026-09-12 — Contracts the Codex cross-review pinned (keep them):**
  (a) `load_settings()` must never let a LEGACY .env tunable stop boot --
  a model-level pydantic error has an empty `loc`, so classify by "does it
  validate with all tunables defaulted?", not by field name. (b) Anything
  in `app.py` that reads a tunable at construction (retention, clip
  window, log level) must read the merged settings.json value:
  `settings.model_copy(update=tunables.model_dump())`. (c) `SidecarIndex`
  hands out its snapshot list and readers iterate it outside the lock, so a
  published list is never changed in place (a new one replaces it); the refresher thread must catch
  everything (its first exception handler had a NameError -- the test
  `test_refresher_survives_a_scan_exception` guards it). (d) Nightly jobs
  run TWO cloud phases; Pi-side wait wrappers = 2 x CLOUD_JOB_CEILING.
  Declined findings: kickoff-dir pruning vs in-flight jobs (daemon
  serializes; current run exempt), backoff edge cases (bounded by the 24h
  cap). Codex auth gotcha: `codex login status` can say "Logged in" with
  a revoked refresh token; a real `codex login` (browser callback) is the
  only fix -- verify with a cheap `codex exec` before relying on it.
- **2026-10-11 — Cloud training is GPU-step-bound, not dataloader-bound;
  "auto" GPU is L40S.** Synthetic-frame Modal benchmark at the pipeline's
  settings (yolo26n freeze=10, batch 32, imgsz 640, RAM cache, cpu=8): L4
  180 img/s, L40S 416-435, A100-40GB 184 (no faster than L4), H100
  445-478; 16 cores/workers changed nothing; GPU util 30-60% everywhere =
  per-step overhead, so throughput scales with batch. L40S is ~2.3x L4
  AND cheaper per trained image ($1.60 vs $2.02 per million incl.
  cpu+memory). The ceiling-fit cap uses per-GPU rates
  (`hygiene.TRAIN_IMAGES_PER_SECOND`, scaled down by batch/32, unmeasured
  GPUs keep 60); the old flat 60 trimmed the Sep 7 run to 32 of 80 epochs
  while it was still improving. The GPU reaches the container in
  `recipe["gpu"]`: `DOGGY_TRAIN_GPU` exists only on the launching machine.
  Benchmark a GPU before adding its rate. Worst-case hung run on L40S is
  ~$25 (10h ceiling). Modal now requires a payment method on file for ANY
  GPU, T4 included ("Please add a payment method to use <GPU> GPU
  functions", policy change between Sep 7 and Oct 11). A Pi without
  internet can't refresh `jobs/billing.json`, so a stale "credits spent"
  file silently keeps the credit gate closed (Sep 13 - Oct 11: zero jobs).
- **2026-10-11 — Schedule + labeling GPU (user-decided).** Label weekly
  (`label_interval_hours` 168, at `nightly_prelabel_hour`); train every
  `train_interval_hours` 336 but ONLY on the pass right after a labeling
  pass (`FRESH_LABELS_SECONDS`), so every run trains on fresh auto-labels
  (~twice a month). Escapes so it can't deadlock: nothing awaits labels, or
  the labeler is in failure backoff (`trainer_daemon/queue.py`
  synthesize_job, labeling checked first). Labeling GPU is chosen
  separately (`AUTO_LABEL_GPU` -> `DOGGY_LABEL_GPU` -> `run_prelabels`):
  yolo26x one-frame-per-call on real mirror frames, cpu=4: T4 21 frames/s,
  L4 38, L40S 81.5 -> L40S same $/frame as L4 at 2x speed, T4 priciest per
  frame. Batched ultralytics predict over a path list OOMs (17.6 GiB ask at
  batch 8 or 32) -- not worth chasing at ~10 min per 46k frames.
- **2026-10-11 — Training cost is the recipe, not the GPU.** The Sep 7
  run's epoch was 13,929 real frames + 41,787 pre-written blur/motion/dark
  copies (75% copies) and every run re-learned from stock yolo26n. Now:
  `augment` = auto|all|one|off (`build.augment_mode`; auto = all 3 copies
  below `AUTO_ALL_VARIANTS_BELOW` verdicted frames -- the new-install case --
  then ONE copy per frame, picked by a stable stem hash); auto batch 128
  (`BATCH_TIERS`; L40S 32->422, 64->468, 128->532, 256->540 img/s, so 128
  is the ceiling; ultralytics accumulates to an effective batch of 64, so 128
  also halves the optimizer steps); every run starts from the deployed
  model's weights `pipeline/models/champion.pt` (`training.start_weights`,
  fresh from yolo26n when absent) and a gate-deployed run replaces it
  (`pipeline.promote_champion`, copy-then-rename). Seeded from
  training-runs/20260907-011158/best.pt (NCNN md5 matched the Pi's model;
  backup in ~/watchdoggy-backups/). **A manual/Mac-side deploy must also
  copy its best.pt to pipeline/models/champion.pt**, or the next run warm-
  starts from a stale model. Robustness (stress row) is an indicator, not a
  gate: if "one" copy weakens it, set augment to "all".
- **2026-10-11 — Augment copies are for small datasets only.** `augment`
  auto = all 3 copies below `AUTO_ALL_VARIANTS_BELOW` (3,000 verdicted
  frames), OFF above (user-decided: 30k+ real camera frames cover night and
  blur; ultralytics' hsv_v covers brightness but nothing synthesizes blur).
  Watch the report's stress row (new vs deployed under blur/dark/shift):
  if blur catches slip, set augment to "one".
- **2026-10-11 — Warm start trains on ALL the data; gate on hand + auto
  labels (user-decided).** Training only on frames newer than the champion
  (plus 1:1 replay) was built and dropped the same day: after one copy per
  frame, batch 128 and the warm start, it saved ~$1-3 per run for a
  forgetting risk and cutoff bookkeeping. Every run fine-tunes
  `champion.pt` on the full dataset for the full schedule. The auto-train gate `min_new_labels` counts
  hand + auto labels (`queue.labels_since`), default 1000: hand labels
  alone run ~100 a month.
- **2026-10-11 — NCNN bundles export at the camera shape (480, 640); never
  pass imgsz when scoring a bundle.** The square export spent 25% of every
  inference on letterbox padding (160 of 640 rows grey); `EXPORT_SHAPE`
  is 1.30x faster per frame. Scored correctly it matches the square bundle
  on the exam (135/4 vs 137/3; 5-vs-3 discordant dog frames = noise) and
  PyTorch at that shape (136/4). Passing `imgsz=640` to a 640x480 bundle
  makes ultralytics square the frame for a graph built for 640x480 and the
  score collapses (109/7) -- that first looked like a pnnx bug; pnnx
  20260526 and 20260704 export identically. `evaluation._max_dog_conf` and
  `consensus._nano_scores` predict without imgsz (the jury runs the
  DEPLOYED bundle, so this fix had to reach the Pi before any 640x480
  model did); the Pi detector never passed one.
- **2026-10-11 — Full 120-epoch schedule, no early stopping
  (research-backed, user-decided).** `patience=epochs` in
  `training._train_local`: ultralytics' own default is epochs 100 /
  patience 100 (never fires); the gains come from the final phase
  (lr decays to lrf=1%, close_mosaic=10, the YOLOX recipe) and can appear
  after a plateau (epoch-wise double descent); our old patience 20 on a
  379-frame val quit before it. Epochs 80 -> 120: ultralytics accumulates
  to nbs=64 but never scales lr with batch, so batch 128 halves updates per
  epoch; 120 x ~29k / 128 ~= 27k updates, like the Sep 7 run that was still
  improving at its end. Auto optimizer is MuSGD (lr0 0.01) above 10k
  iterations, AdamW below. One-off experiment: train job param
  `compare_init` (job-only, never a setting) trains fresh-from-yolo26n
  beside the warm start on the same build, gates both, keeps the better
  (`pipeline.pick_start`, Ash & Adams 2020 warm-start gap); both scores
  land in recipe.init_compare.
- **2026-10-11 — The Modal Volume (v1) is the training bottleneck: too many
  files.** watchdoggy-train-2 is a v1 volume; Modal's guidance is under
  50k files (per-file latency scales with the count; hard cap 500k
  inodes). pipeline/mirror alone holds ~192k (jpg + json per frame, flat).
  Measured with a cold container: 4.9 frames/s serial, 14/s with 32
  threads, while a fresh small volume read the same 90 KB files at 431/s
  serial and 1,975/s parallel. Labeling 46k frames ran at ~6/s with the
  L40S 95% idle (~2h), and the container itself missed heartbeats
  ("Modal Client -> Modal Worker ... Deadline exceeded", UTC stamps, i.e.
  container-side) during the read storms. `dataset.read_frames` now reads
  ahead in parallel (prelabel, jury, build) and prelabel logs progress and
  checkpoints the cache every 2,000 frames. FIXED same day: pipeline now
  uses watchdoggy-train-3, a v2 volume (`modal volume create --version=2`;
  `Volume.from_name(..., version=2)`, never create_if_missing which makes
  v1), mirror files in day folders (`mirror_sync.shard_of` = first 5
  timestamp digits, ~1.16 days; v2 caps a folder at 262,144 files; readers
  go through `config.mirror_path`/`mirror_glob`, flat on a Mac pull).
  v2 read 8k sharded files at 1,120/s serial. Migration: Modal has no
  v1->v2 tool; a 48-container parallel copy moved 191,991 files (9.2 GB)
  in ~80 s (the v1 limit is per container), vs ~4.5 h re-uploading from
  the Pi. The Pi's upload manifest stayed valid. v2 is beta: the Pi holds
  the originals, so the worst case is a re-sync. Old volume kept briefly.
- **2026-10-11 — Cloud runs survive a dropped Pi; the jury batches across
  containers.** Kickoffs `spawn()` their cloud call, write its id to
  `jobs/<job>.call` (`--call-file`), then wait; the trainer runs
  `modal run --detach`, and on a non-zero exit or a hung-client timeout it
  runs `modal_pipeline.py::collect --call-id` (Modal keeps results 7
  days). Labeling is ONE cloud call (`run_label_pass`: GPU labeling, jury
  plan, `run_consensus_chunk.map` over 4,000-frame chunks, merge) so a
  disconnect can't strand the jury step. **Never batch an NCNN model in
  ultralytics:** its NCNN backend reads only `im[0]` of a batch and
  silently drops the rest; the jury and every gate/eval score bundles one
  frame per call and parallelize across containers instead. Not covered
  yet: a Pi reboot mid-run (the tmp out dir is gone; the next pass redoes
  the work, mostly cached).
- **2026-10-11 — Applying a big labeling pass on the Pi must be chunked
  and niced.** The month-backlog jury returned 38,927 auto-labels; the
  trainer posted them in ONE `apply-cloud-results` request (180 s
  timeout). The server needed ~17 min, the client timed out, and the
  per-frame fallback re-posted every frame over HTTPS at ~4/s (hours)
  while the server was still applying the batch; detector FPS fell to
  0.7-0.9 for the duration. Now `trainer_daemon/apply.py` sends
  `APPLY_CHUNK` (1,000) frames per request and falls back per-frame only
  for a failed chunk, and the handler lowers its thread to
  `WEB_WORKER_NICE`. A FastAPI sync handler keeps running after its
  client times out: check sidecar mtimes before assuming a timed-out
  write did nothing.
- **2026-10-11 — Machine boxes reach the Pi by "what the Pi lacks", not
  "what this pass computed".** The labeling pass that computed 46k boxes
  died on the empty jpg after its cache checkpoints; the rerun found them
  cached, so `fresh_prelabels` never sent them and 46,188 sidecars had no
  boxes on the label page (the jury and training read the cloud cache and
  were fine). The shipped index now carries a 5th field, `has_boxes`
  (`mirror_sync._write_index`); `pipeline.fresh_prelabels` sends new boxes
  plus every cached frame the index marks as lacking them. Index readers
  take `entry[:4]`. Unplugging the Pi mid-write leaves 0-byte jpg + json
  pairs (two on 2026-10-11 13:23): every reader must skip an empty file,
  and `apply-cloud-results` counts one as missing instead of failing the
  batch.
- **2026-10-11 — Mirror uploads are sized by bytes.** Every label change
  edits a sidecar, so the sync after a big labeling pass re-uploads tens of
  thousands of 1-3 KB json files. At a flat 100 files per request (plus a
  10 MB manifest rewrite per request on the SD card) 39k sidecars took
  ~20 min of a 26 min pass. `mirror_sync.upload_chunks` caps a request at
  8 MB or 2,000 files, which keeps jpg requests the same size.
- **2026-10-11 — Both models must agree on a dog (user rule).** The jury
  no longer auto-labels "dog" on the nano alone (>= 0.85 with X seeing
  nothing): those frames get a `disputed` flag for the human
  (`consensus.SOLO_DOG_DISPUTE_CONF`). An auto-labeled dog trains only on
  X's box; the live sidecar box fallback (`fusion._fallback_dogs`) applies
  to human-labeled frames only (the human is the second judge). Found
  because the build dropped 312 boxless solo-dog autos and boxed 2,315
  more with the nano's own live box; a same-day rescue that re-asked the
  nano for boxes was reverted for the same reason. `_jury_id` hashes a
  rule tag as well as the numbers: a rule that changes meaning without
  changing a constant must change the tag, or the old jury's memory
  survives it. Also remember the build's near-duplicate check: under its
  first rule (hash only, dogs exempt, until 2026-12-31) the Oct 11 epoch was
  34,515 images from 69,709 verdicted frames.
- **2026-10-11 — Every phase logs its time.** `config.phase(name, timings)`
  times a pipeline phase; `full_run` ends with a `[pipeline] timings:` line
  and returns `timings` (in summary.json). Labeling, each jury chunk, the
  label pass, mirror sync (scan, files/s, MB/s, index), the Pi apply
  (frames/s) and every trainer job ("done in N min") report the same way.
  Check these before guessing where a slow run spent its time.
- **2026-10-11 — NCNN oversubscribes Modal containers; cap its threads.**
  A Modal container with `cpu=8` shows 21 host cores to `os.cpu_count()`
  and sched affinity; Modal sets `OMP_NUM_THREADS=8`, which torch honors,
  but NCNN sizes `opt.num_threads` from the big-core count (21) and ignores
  it. The extra threads exhaust the allowance and throttle the whole
  container: post-training NCNN scoring ran at ~3 frames/s (deploy-truth
  ~8 min, stress test 30+ min) and the container's Modal client missed its
  heartbeats ("Modal Client -> Modal Worker ... Deadline exceeded"), which
  is the likely cause of the Sep 7 run dying in that phase. Fix:
  `config.cap_ncnn_threads()` (called from `_point_kitchen_training_at_volume`)
  subclasses `ncnn.Net` so every net ultralytics creates gets
  `num_threads = OMP_NUM_THREADS`. Check `nproc` (honors OMP_NUM_THREADS)
  against `os.cpu_count()` before blaming the GIL or the model.
- **2026-10-12 — Train the head NCNN ships; YOLO26 phases it out.** NCNN
  has no top-k op, so `export` drops YOLO26's end-to-end head and the Pi
  runs the classic one-to-many head. YOLO26's `E2ELoss` decays that head's
  loss weight 0.8 -> 0.1 over the configured epochs (ultralytics
  `utils/loss.py` E2ELoss.decay, updated per epoch), and Ultralytics' val
  (best.pt selection) scores the end-to-end head. The Oct 11 120-epoch run
  ended with a starved classic head: on the 190-dog exam its classic head
  caught 132 @0.7 vs 156 for its own end-to-end head; the epoch-91 snapshot
  (weight ~0.27) caught 153 and beat the champion; the NCNN gate lost 26 vs
  21 errors. Labels and the missing blur copies were ruled out (epoch 91
  matched the champion on the same data; missed dogs were no blurrier).
  Fix: `training._train_local` and `scripts/modal_train.py` set
  `model.model.yaml["end2end"] = False` before `train()` (the trainer
  rebuilds from that yaml: classic `v8DetectionLoss`, every classic weight
  transfers, only `one2one_*` keys drop), and `evaluation.evaluate` scores
  `.pt` models with `end2end = False`. When a PyTorch score and an NCNN
  score disagree, compare `end2end` on vs off before blaming the export.
- **2026-10-12 — The labeler (yolo26x) is fine-tunable; its identity is
  its weights.** The active labeler is `pipeline/models/labeler.pt` when
  present, else stock `yolo26x.pt` (`config.labeler_identity`, resolved
  at import, so a container sees one labeler for its life). Stock keeps
  `prelabel-cache.json`, tag `yolo26x` and today's jury id byte for byte;
  a fine-tuned labeler gets `prelabel-cache-<digest12>.json`, tag
  `yolo26x-kitchen-<digest8>` (the Pi re-sends boxes on a tag mismatch via
  the index's 6th field) and its digest in `_jury_id`. After a labeler
  change the jury re-judges every auto-label once (`jury-labeler.json` is
  the labeler-of-record; missing = stock) and the Pi drops auto-labels it
  no longer backs (`clear_auto`, never a human label). The record moves on
  when the cloud pass ends, so every re-judge outcome waits in
  `jury-pending-rejudge.json` until the shipped index shows it. **The
  labeler trains and is scored with YOLO26's end-to-end head ON**: it
  labels as a `.pt` (`dataset._label_batch`), the opposite of the NCNN
  small model (2026-10-12 head entry). `kitchen_training.labeler`: COCO ids
  (person 0, dog 16, all 80 names) so the head keeps its weights; hand
  frames x3 plus 8,000 agreed autos; frames within 30 s of an exam frame
  stay out; AdamW pinned at lr0 0.000119 (auto would pick MuSGD above 10k
  iterations); swap only on fewer exam errors AND a one-sided sign test
  p < 0.05 on the disagreements AND a jury replay no worse; promotion
  (copy-then-rename `last.pt` -> `labeler.pt`) happens in the cloud, then
  the Pi queues one prelabel pass. Rollback: `modal volume rm
  watchdoggy-train-3 pipeline/models/labeler.pt` plus a labeling pass.
  Fill `hygiene.LABELER_IMAGES_PER_SECOND` from a run's steady rate
  (epoch 2 on, from results.csv); the overall rate includes warmup and
  reads low. Oct 12 probe (3 epochs, 10,196 images per epoch): 89 img/s
  steady on L40S at batch 16, 14.7 min and $0.77 in the cloud.
- **2026-11-01 — "The Pi is unreachable" means WiFi died while Linux ran;
  read netwatch's records before anything else.** Oct 28: the Pi dropped
  off the LAN and needed a power cycle. systemd feeds a 1-min hardware
  watchdog, so a kernel hang reboots by itself; the detector kept saving
  frames, so only the network was gone. journald is volatile
  (`reduce-sd-writes.sh`, user-decided), so the power cycle erased the
  evidence. Risk factors found: two ASUS mesh nodes tied at -59 dBm on 5 GHz
  channel 100 (DFS) with the Pi switching between them, WiFi power save on;
  no undervoltage. Now `doggy-netwatch` (`scripts/netwatch.sh`, run as root
  from the app dir by a unit `deploy-to-pi.sh` installs; it exits when its
  file's cksum changes and systemd restarts the new version, so self-update
  keeps it current with no SSH. The app user `doggy` has NOPASSWD sudo and
  the service has NoNewPrivileges=no, so root running an app-user file adds
  no privilege; if that sudo is ever removed, switch to a root-owned copy
  installed by `doggy-install-code`): writes `/var/log/doggy-netwatch/incident-*`
  after ~1 min down (snapshot + 30 min of journal, survives the reboot),
  recovers via radio toggle -> node re-pick -> driver reload (unload the
  `brcmfmac_cyw` helper first) -> reboot, and names the step the network came
  back after. It auto-locks the NM profile's BSSID to the current node
  (`nmcli connection modify` persists into `/etc/netplan/90-NM-*.yaml`). The
  dashboard's "Find a better connection" (`web/routers/wifi.py`) only drops
  `wifi-repick.request` in the app dir (the web user can't change NM
  profiles); netwatch scans and pins the strongest 5 GHz node at >= -75 dBm
  (2.4 GHz always reads stronger and shares the radio with the BT speaker).
  In the first live test, NetworkManager left to itself joined the other
  node instead of the 3 dB stronger one it had just left, so a re-pick scans
  and pins. Power save stays ON on
  purpose (one change at a time); if incidents show driver lock-ups, set
  `wifi.powersave = 2` in NetworkManager conf.d. After any power cycle also check the speaker
  (`bluetoothctl info <mac>` Connected): on Oct 28 it never reconnected and
  the deterrent played into the headphone jack for 3.5 days. Dashboard API
  is HTTPS on 8443 (8000 serves only the CA page); curl `doggypi.local` from
  the Mac stalls on IPv6, so use the IP.
- **2026-12-26 — Keep the Pi on 5 GHz; its 2.4 GHz link connects and then
  carries no traffic.** Three of three logged fresh joins to the router's
  2.4 GHz node got an address but the router did not answer until a radio
  toggle (the Dec 25 outage was one), each today followed by
  `WNM: Preferred List Available` (the router steering clients away, likely
  cause, unproven). Loss was 7-10% on 2.4 GHz and 0% on 5 GHz. The Nov 10
  router swap had put the auto-lock on 2.4 GHz, so `move_to_5ghz` in
  `scripts/netwatch.sh` now moves off it at start and hourly, undoes a move
  that does not reach the gateway, and an outage re-pick skips the locked
  node. **Never `nmcli connection modify --temporary` on a netplan profile:**
  saving it afterwards made NetworkManager 1.52 delete the profile
  (`connection-removed`) and only a reboot brought WiFi back. Stub tests
  cannot catch that. Test WiFi changes on the Pi with an undo armed first:
  `systemd-run --on-active=240` that restores the released script and
  reboots, cancelled once the new version is confirmed. `GET /api/speaker`
  reports the speaker set in `doggy-bt.service`; null means none or unknown.
- **2026-12-26 — The app is one page without a build step (`web/static/`).**
  `index.html` + `app.css` + ES modules in `js/`, no CDN (the Pi is offline).
  `js/state.js` turns `/api/status` into the one state the page shows; it is
  pure and `tests/web/test_state_js.py` runs it in Node. An open page reloads
  itself when `boot` in the status changes, so an update reaches old tabs.
- **2026-12-26 — Safari never closes an MJPEG `<img>`.** Removing or replacing
  `src` leaves the stream open, so moving between pages used up all four slots
  and every open stream costs detector time. `js/live.js` reads
  `/stream.mjpg?raw=1` with `fetch` and aborts it. `raw=1` sends the same bytes
  as `application/octet-stream`, because WebKit takes a multipart response
  apart before `fetch` can read it, and each part carries `Content-Length`.
  Keep ONE live picture per page (`showPicture`), and check stream changes in
  WebKit as well as Chromium (`GET /api/status` does not show the viewers).
- **2026-12-26 — Browser behavior the settings and live view depend on.** A
  time field fires `change` after every typed digit, so a save must leave the
  field alone (`changeWindow` in `js/settings.js`); redrawing it
  saved half-typed times. Settings saves run one after another (`inTurn`),
  because each one sends a whole list built from the last answer. A browser
  refuses full screen on a `<dialog>`, and full screen on `<html>` paints the
  page over the open dialog, so `js/live.js` uses a child of it (`#fall`).
- **2026-12-26 — Docs pictures show a drawn kitchen.** The repo is public. Any new screenshot needs drawn or invented pictures.
- **2026-12-27 — Another website could command the dashboard.** With no login, a
  page on any site open in a home browser could POST without a body
  (`/api/events/clear` deleted every visit) and open `/ws/talk`, in Chromium,
  WebKit and Firefox. `_OwnPageOnly` in `web/app.py` refuses every request that
  is not GET, HEAD or OPTIONS, and every websocket, whose `Origin` differs from
  `Host`. Scripts send no `Origin` and pass. So a GET must never change
  anything, and a proxy in front must keep the `Host` header. Every answer
  sends `frame-ancestors 'none'`: inside another site's frame a click carries
  the dashboard's own `Origin`. That rules out embedding it, for example in a
  Home Assistant panel.
- **2026-12-31 — At 136k photos the clean-up stopped detection for about a
  minute and slowed it for almost four more.** `prune` ran on the detect loop
  and opened every sidecar to see what is labeled; then the index copied its
  whole list once per deleted photo. Now `DatasetCapture` starts the clean-up
  on a nice-15 thread, and it asks the shared `SidecarIndex` (made in
  `app.py`, `dataset.index`) what is labeled and how big the files are, so it
  opens only the sidecars of photos about to go. Keep these: (a) the last
  look at a sidecar and the deletion happen under
  `dataset_prune.sidecar_writes`, which `sidecars.editing` also holds, so a
  label can't arrive in between. Code that edits a sidecar goes through
  `editing`. (b) A sidecar that exists and can't be read keeps its photo: a
  power cut during a label write leaves it empty. (c) Only photos older than
  the one being saved go: a newer one may still wait for its sidecar. (d) The
  clean-up starts before the write, because a full card fails the write.
  (e) Index rows of frames no person judged hold only `_ROW_KEYS`; read the
  file for boxes. (f) A loop that takes `sidecar_writes` again and again sleeps
  `LET_OTHERS_IN` in between: without it a label save waited for the whole loop.
- **2026-12-31 — Photos may use half of the card (a share is user-decided,
  so every card size works; 32 GB is the smallest).** `DOGGY_DATASET_CARD_PERCENT`
  changes the default of 50. That is about 15 GB on a 32 GB card, where the
  system takes about 9 GB. The clean-up also keeps 3 GiB free (`KEEP_FREE_BYTES`, in bytes
  because an update needs the same room on every card). The lower limit wins and
  the log names it. `DOGGY_DATASET_CAP_BYTES` is gone and ignored in an old .env.
  A bigger card holds more photos, and the photo index in memory grows with them
  (223 MB at 136k photos, measured on a Mac). While labels alone are over the
  limit, each daily clean-up deletes every unlabeled photo and logs a warning.
- **2026-12-31 — Near-duplicate photos are removed automatically, and
  training uses the same rule (user-decided).** A photo repeats an older one
  when both have the same label, their 64-bit hashes differ in fewer than 6
  bits, and no block of a 32x24 gray thumbnail differs by more than 15 levels.
  The hash alone also pairs different people and different dogs. On 54,630
  real photos the rule removed 21,869 of 26,221 empty, 637 of 12,178 person
  and 3,089 of 16,231 dog. Never removed: photos with a human label, and
  unlabeled, disputed or unreadable ones, and those saved for the sound itself
  or marked by the user (`_EXEMPT`); later photos of the same visit can go. This is the one case where a photo with an
  automatic label is deleted. `reaction/dataset_duplicates.py` runs on the
  clean-up thread before the storage limit and rests `PACE_SECONDS` after each
  photo, 45 minutes of rests in the first pass over 136k photos (its work is
  6 minutes on a Mac, not measured on the Pi); a restart goes on where it
  stopped, from `dataset/.fingerprints` (784 bytes per kept photo).
  Training has its own copy (`KeptFrames` in `kitchen_training/build.py`,
  used by `labeler.py` too) because the cloud container has no `doggy`
  package. Change both together:
  `tests/kitchen_training/test_near_duplicates.py` compares them. In
  training, dogs are thinned too, hand-labeled frames never, the exam never.
  The check while saving (`CapturePolicy.duplicate`) still uses the hash
  alone against the last 16 saves.
- **2026-12-31 — A cloud copy that outlives its photo costs money.** The
  shipped index doesn't list it, so every labeling pass judges it as a new
  photo. `mirror_sync` deletes with 32 threads, retries, and keeps what it
  could not delete in the manifest for the next sync. Modal's delete rate is
  not measured; the sync prints it.
- **2026-12-31 — Polars and SQLite were measured for the photo index and left
  out.** On a Mac at 136k photos Polars counts in 2 ms (Python about 200 ms)
  and its table takes 12 MB, but it adds 150 MB to the install and changes
  uv.lock, and a start still has to open every file. A SQLite copy of the
  index would cut the CPU of the start-up scan to about a third; it is a
  second copy of the labels to keep right, for a scan that runs once per
  start.
- **2026-12-31 — Every cloud job's cost is estimated before it starts, and a
  job the credits left don't cover is skipped (user-decided).** The Dec 29
  training started with $13.75 left, needed about $16, finished all 120 epochs
  and was stopped at Modal's spend limit before anything reached the volume.
  The Pi's log ends in "ended without a result"; the reason ("has exceeded its
  spend limit") is on the last line, from the `collect` call. `runs.job_cost`
  counts the labeled photos on the device: $1 plus $1.60 per million images
  trained on an L40S, plus 10%, which came out 8 to 27% above the last five
  runs. The caps in `runs.py` mirror `kitchen_training/hygiene.py` (the
  trainer's environment can't import it); a test compares them. `fit_epochs` starts cutting epochs at about 89k training photos (it
  assumes 350 img/s; the Dec 29 run did over 550), so the estimate stops at
  about $20. A skipped automatic job is written as `refused` once a day.
  `cost_usd` of a run can miss its last cents: Modal's billing lags.
- **2026-12-31 — A streaming response must yield even when it has nothing to
  send.** Starlette drops a viewer who left only between two yields. Right
  after a restart no picture comes, so `/stream.mjpg` kept the slots of pages
  that had reloaded, and the newest-wins rule pushed out a viewer who was
  still there ("Open to resume"). The loop now yields `b""`.
- **2026-12-31 — A page learns of an update before the restart.**
  `trainer_daemon/update.py` writes `jobs/update-progress.json` and waits
  `NOTICE_S`, so open pages can count down while the server is gone
  (`state.js` "updating", at most 10 minutes). After the restart the first
  picture ends it.
- **2026-12-31 — What a restart or power cut leaves behind.** `write_text`
  empties a file and then fills it. The web and clean-up threads are daemon
  threads, so an exit in between left an empty sidecar in 11 of 40 tries while
  labels were being written; `main()` now takes `sidecar_writes` last and
  keeps it. Job results and `.upload-manifest.json` are written beside the old
  file and moved over it: an empty result stopped every trainer pass (updates
  included), and a torn manifest left removed photos in the cloud for good,
  because it is the only record of what the cloud holds. Sidecars stay
  in-place writes, since a move changes the folder's mtime and makes the index
  list it. While the first index build after a start runs, each Training page
  can hold a server thread; about three open pages can use up all 40.
