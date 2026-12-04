# SAM 2.1 vs SAMURAI -- baseline comparison harness

Zero-shot visual object tracking comparison on LaSOT using the **same SAM 2.1 checkpoint** for both
trackers. No training or fine-tuning. Everything lives under `experiment/`; the original SAMURAI/SAM 2
sources are untouched.

> **Project rules (see `../AGENTS.md`):** GPU = physical **GPU 2 only** (`CUDA_VISIBLE_DEVICES=2`);
> datasets live on `/4T_2` (nvme0n1); always use the conda env `samurai`; long jobs run in tmux.

## 0. Status -- what is verified and what is not

| Item | State |
|---|---|
| Environment (conda `samurai`, torch 2.11+cu128 on Blackwell, SAM 2 `_C` ext) | built, GPU 2 verified |
| Baseline == original SAM 2.1 | **verified** bit-identical to upstream `c2ec8e1` on two clips ([docs/CODE_ANALYSIS.md](docs/CODE_ANALYSIS.md) §4); effect on occlusion videos **not yet measured** |
| Dataset loader, metrics, resume/failure isolation, debug hooks, report/plots | implemented, **65 unit/integration tests pass** (GPU tests use a non-LaSOT demo clip) |
| Metrics vs reference code | numerically cross-checked against pytracking's evaluation functions (8 random sequences) |
| **LaSOT data** | **not on this machine yet** -> **no LaSOT number exists yet** (Smoke/Small/Full benchmark not run) |
| Google Drive upload | implemented, tested against an in-memory fake Drive (73 tests total); OAuth helper + smoke-upload script ready; **never run against real Drive** until you authorise (README 7) |
| Paper-number comparison, paper-vs-code review, Base+ run, OTB100 | not done (see §9) |

## 1. Environment

```bash
conda activate samurai          # python 3.10, torch 2.11.0+cu128, torchvision 0.26.0+cu128
export CUDA_VISIBLE_DEVICES=2
```

**Hardware:** the actual GPUs are 4x NVIDIA RTX PRO 6000 Blackwell Max-Q (97 GB each); this project uses physical GPU 2 only. (The task brief's mention of an RTX A5000 24 GB was a documentation error; all FPS / VRAM numbers refer to the RTX PRO 6000.)

Built by following `../README.md` with these deviations (needed on this machine):

* PyTorch cu128 wheels (the RTX PRO 6000 Blackwell GPUs are sm_120).
* `pip install --no-build-isolation -e sam2` -- otherwise pip builds the CUDA extension against a second,
  PyPI torch downloaded into an isolated build env.
* `numpy==1.26.4`, `opencv-python<4.11` because `matplotlib==3.7` (pinned by the README) does not import with numpy 2.
* extra: `pytest`, `google-api-python-client`, `google-auth-httplib2`, `google-auth-oauthlib`.

Checkpoints: `../sam2/checkpoints/sam2.1_hiera_{tiny,small,base_plus,large}.pt` (git-ignored; SHA256 of the ones
used is written into every run's `configs/run_info_*.json` and the report).

## 2. Data (LaSOT) -- **required before any benchmark**

Not present on this machine (searched `/4T`, `/4T_2`; `/4T_2` itself is root-owned, so the user-writable `/4T_2/GB_datasets/` is used instead of the `/4T_2/datasets/` example in AGENTS.md). Official page: <https://vision.cs.stonybrook.edu/~lasot/>
(the test split = 280 sequences, listed in `testing_set.txt`). Check the download size on that page before
starting; `/4T_2` has ~1.3 TB free (measured), `/` and `/4T` must not be used for datasets.

```
/4T_2/GB_datasets/LaSOT/
  testing_set.txt
  <category>/<category>-<id>/{img/00000001.jpg ..., groundtruth.txt, full_occlusion.txt, out_of_view.txt}
```

```bash
export LASOT_ROOT=/4T_2/GB_datasets/LaSOT        # or pass --data-root
ln -s /4T_2/GB_datasets/LaSOT ../data/LaSOT       # optional, matches the original scripts
```

Only the `testing_set.txt` sequences are needed. The loader validates frame files, GT rows, the occlusion /
out-of-view files and the first-frame box; per-sequence problems are reported, never silently ignored.

## 3. Running

Phase A -- smoke test (1-3 sequences):
```bash
cd experiment
CUDA_VISIBLE_DEVICES=2 python run_baseline.py --model sam2 samurai --size tiny \
    --dataset lasot --split test --limit 3 --run-id smoke_tiny --debug
```

Phase B -- small benchmark (10-20 sequences, half with annotated absence, half without; criteria are written
next to the list):
```bash
python scripts/select_subset.py --data-root $LASOT_ROOT -n 20 --seed 0 --out results/subset_20.txt
CUDA_VISIBLE_DEVICES=2 python run_baseline.py --model sam2 samurai --size tiny \
    --videos-file results/subset_20.txt --run-id small_tiny --debug
```

Phase C -- full 280-sequence test split (long; use tmux, resumable):
```bash
tmux new-session -d -s samurai_full_tiny \
  'cd experiment && CUDA_VISIBLE_DEVICES=2 python run_baseline.py --model sam2 samurai --size tiny \
     --run-id full_tiny --debug 2>&1 | tee results/full_tiny.log'
```

Base+ (after Tiny works): same commands with `--size base_plus`.

Useful flags: `--no-resume`, `--autocast {float16,bfloat16,none}`, `--async-loading`, `--deep-check`,
`--no-videos`, `--upload-to-drive`, `--drive-folder-id`, `--upload-every N`, `--paper-reference file.json`.
Re-run only the analysis: `python analyze_results.py --run-dir results/<run-id> --data-root $LASOT_ROOT` (no GPU).

### How the two trackers are built (identical except for these overrides)
| `--model` | config | overrides |
|---|---|---|
| `samurai` | `configs/samurai/sam2.1_hiera_*.yaml` | as shipped (`samurai_mode: true`, Kalman + memory-bank thresholds) |
| `sam2` | same file | `samurai_mode=false` **and** `min_obj_score_logits=0.0` (the fork's default `-1` differs from upstream's `0`; see CODE_ANALYSIS §4) |

## 4. Output layout (`results/<run-id>/`, mirrors the Drive layout)

```
configs/        run_info_*.json (git SHA, packages, GPU, checkpoint SHA256, command), model_<tag>.json, sequences.txt
metrics/        summary_<tag>.json, per_sequence_<tag>.csv, comparison_*.csv/json, kf_summary_*.json, kf_frames/*.csv, all_results.json
predictions/<tag>/<seq>.csv        frame_id,x,y,width,height   (0-based frame id, xywh)
predictions/<tag>/<seq>.meta.json  timing, peak memory, overrides, checkpoint (written last = "done" marker)
debug/<tag>/<seq>.jsonl            --debug logs (SAMURAI internals; no GT inside)
visualizations/{plots,comparison_videos,comparison_images,failure_cases}/
logs/           failures_<tag>.jsonl (every failed sequence + traceback), upload reports
reports/report.md                  numbers only from the files above, `N/A` when not measured
manifest.json                      file inventory with sha256 (created at upload time)
```
`<tag>` = `sam2_tiny` / `samurai_tiny` / ... Colours in overlays: GT green, SAM 2.1 blue, SAMURAI red,
Kalman prediction yellow.

## 5. Evaluation protocol

`sambench/evaluation/metrics.py` follows pytracking's LaSOT OPE code (the lineage of the SAMURAI paper
evaluation, SAMURAI issue #74): inclusive-pixel IoU/centre error, first prediction = GT, zero-size
predictions inherit the previous box, absent target (`full_occlusion` or `out_of_view`) = miss in the
denominator. **Success AUC** = mean over 21 IoU thresholds; **Precision** = centre error <= 20 px;
**Norm. Precision** = normalized centre error <= 0.20 (pytracking convention; the AUC-over-0..0.5 variant is also
saved as `norm_precision_auc`). Not checked: the original MATLAB LaSOT toolkit.

Failed sequences are listed in the report and in `summary_*.json`, with two aggregates:
`evaluated_only` and `failures_as_zero`.

FPS = steady-state `propagate_in_video` with CUDA synchronisation, first frame of each video excluded, excluding
frame loading, model build, mask->box and visualisation (all timed separately in `*.meta.json`). Peak VRAM =
`torch.cuda.max_memory_allocated` per video (includes weights), max over videos. Repeat the run to average
timings; a single run is stored.

Occlusion analysis uses only annotation-derived absence/re-appearance (`evaluation/occlusion.py`; windows of
10/30/50 frames are our own definition). Partial occlusion / fast motion / camera motion are **not** derivable from
the annotation files and are not auto-classified.

## 6. SAMURAI internals (`--debug`)

Logged per frame without modifying `sam2/` (methods are wrapped on the live instance; forwarded unchanged;
`tests/test_gpu_pipeline.py` proves identical boxes with logging on/off): frame index, 3 candidate predicted IoUs,
object score, candidate boxes, selected candidate, Kalman-predicted box, per-candidate KF-IoU (only after the 15-frame
warm-up), KF branch, `stable_frames`, memory frames used. GT-IoU is joined **afterwards** in
`evaluation/kf_analysis.py`. Memory-frame indices are a read-only re-computation of the model's rule (verified by
token count). Details: [docs/CODE_ANALYSIS.md](docs/CODE_ANALYSIS.md).

## 7. Google Drive upload (OAuth 2.0)

Target folder `1d7JXDrDotWTjggFgjc9Ol84Oi1d-lPer` -> `SAM2_vs_SAMURAI/<run-id>/...` (same layout as above).
A folder URL alone gives no permission: the Google account you authorise needs **Editor** access to it.

### One-time setup (you do this in a browser)
1. <https://console.cloud.google.com/> -> project selector -> **New project** (e.g. `samurai-experiments`).
2. **APIs & Services -> Library -> Google Drive API -> Enable**.
3. **Google Auth Platform** (older UI: *OAuth consent screen*): User type **External** (choose *Internal* only for a
   Workspace org); fill app name + support e-mail; **Audience: add your Google account as a Test user**;
   **Data access / Scopes: add `https://www.googleapis.com/auth/drive`**.
   Note: while the app is in *Testing*, refresh tokens expire after **7 days**; set Publishing status to
   *In production* (an "unverified app" warning is shown but works for your own account) to avoid re-authorising weekly.
4. **Clients -> Create client -> Application type: Desktop app** -> download the JSON.
5. Put it on the server **outside the repo**:
   ```bash
   mkdir -p ~/.config/sambench && chmod 700 ~/.config/sambench
   scp client_secret_*.json <user>@<server>:~/.config/sambench/client_secret.json   # run on the laptop
   chmod 600 ~/.config/sambench/client_secret.json                                  # run on the server
   ```

### Authorise without a browser on the server
*Method A - SSH tunnel (recommended)*
```bash
# laptop (keep this session open):
ssh -L 8765:localhost:8765 <user>@<server>
# server:
conda activate samurai && cd experiment
python scripts/drive_authorize.py --client-secret ~/.config/sambench/client_secret.json
```
Open the printed `https://accounts.google.com/...` URL in the **laptop** browser, sign in with the account that has
Editor access, *Advanced -> Go to ... (unsafe)* if Google warns, allow. The redirect to `localhost:8765` travels through
the tunnel and the script saves the token to `~/.config/sambench/drive_token.json` (mode 0600).

*Method B - authorise on the laptop, copy only the token*
```bash
# laptop:
pip install google-auth-oauthlib google-api-python-client
python drive_authorize.py --client-secret client_secret.json --token-file drive_token.json --open-browser --no-folder-check
scp drive_token.json <user>@<server>:~/.config/sambench/drive_token.json && chmod 600 ~/.config/sambench/drive_token.json
```
(`scripts/drive_authorize.py` only needs `src/` on the laptop's path; copy `experiment/` or use Method A.)

### Check and use
```bash
python scripts/drive_smoke_upload.py          # uploads 1 tiny file, downloads it back, compares sha256
python upload_results.py --results-dir results/<run-id> --drive-folder-id 1d7JXDrDotWTjggFgjc9Ol84Oi1d-lPer
python run_baseline.py ... --upload-to-drive --drive-folder-id 1d7JXDrDotWTjggFgjc9Ol84Oi1d-lPer
```
The smoke file lands in `SAM2_vs_SAMURAI/_auth_check/` and is left there (no code path deletes anything).

### Safety
* Secrets/tokens live outside the repo; the code **refuses** to read/write them inside a Git work tree unless Git ignores
  them and they are untracked. Root `.gitignore` and `experiment/.gitignore` ignore `client_secret*.json`, `token.json`,
  `drive_token*.json`, `credentials*.json`, `*service_account*.json`, `secrets/`.
* The token grants **full Drive access** for that account (scope `drive` is required to write into an existing shared
  folder; `drive.file` is not enough). The uploader only creates/updates inside the target folder and has no delete call.
  Revoke any time at <https://myaccount.google.com/permissions>.
* Service-account alternative (no browser): `--service-account key.json` + share the folder with the service account's e-mail.

Upload behaviour: success is reported only after each file is re-read from Drive with matching md5/size/parent; unchanged
files are skipped (`.upload_state.json` + live re-check); transient errors retry with backoff; failures are listed
with a "re-upload needed" set; local files are never modified. Checkpoints (`*.pt` ...) and `*.npy` are excluded by
default; files > 1 GB are skipped and listed.

## 8. Tests

```bash
cd experiment
PYTRACKING_REF=<pytracking checkout> SAMPLE_FRAMES_DIR=<dir of jpg frames> CUDA_VISIBLE_DEVICES=2 pytest tests -q
```
Without the env vars the pytracking cross-check and the GPU tests are skipped. The GPU tests use frames from the SAM 2
demo clip with a placeholder GT -- they test code paths, not accuracy. `PYTRACKING_REF` is only read at test time
(pytracking is GPL-3.0; nothing is copied here).

## 9. Not done yet / known limitations

1. **No LaSOT results** (data missing) -> Phases A-C and Base+ not run; the report tables are `N/A` until then.
2. Google Drive: never exercised against the real service.
3. Paper numbers not filled in (`--paper-reference`), paper-vs-code comparison not written.
4. Effect of the `min_obj_score_logits` difference between fork and upstream is unmeasured on occluded targets.
5. Baseline equals upstream **Oct-2024** SAM 2.1, not current HEAD.
6. OTB100: `--dataset` is a single-choice flag; the loader/runner are dataset-agnostic enough to add one, but it is not implemented.
7. Timing: one run per setting; no repeated-run averaging yet. Timings from the sanity run in the dev notes are not benchmark numbers.
8. LaSOT attribute labels (partial occlusion / fast motion / camera motion) are not integrated.

## Motion-model ablation (branch `research/adaptive-motion-samurai`)

Extra `--model` presets: `samurai-ca`, `samurai-adaptive-cv`, `samurai-adaptive-ca` (= `samurai` + `++model.motion_model=...`;
the built model is checked for the requested `motion_model`). Motion hyper-parameters are accepted by `--override`
(e.g. `--override adaptive_lambda_r=2.0 --tag-suffix=-lr2`). `--debug` additionally logs the adaptive filter's
confidence / r_scale / NIS / q_scale per frame.

* `scripts/run_motion_ablation.sh` -- equivalence check of `cv` against `results/full_tiny`, full runs, FPS timing run, report.
* `scripts/motion_ablation_report.py` -- comparison.csv/json, attribute_comparison.csv (official LaSOT attribute labels from
  `/4T_2/GB_datasets/LaSOT_Evaluation_Toolkit/annos/att`), figures/01-10, experiment_config.yaml, environment.json, report.md.
* `scripts/synthetic_motion_eval.py` -- CPU synthetic scenarios.
* Tests: `tests/test_motion_models.py` (filters), `tests/test_motion_integration.py` (Hydra config -> model wiring).

See `../docs/motion_models.md` and `../docs/baseline_analysis.md`.
