# Dataset notes (no patient rows here, only structure and issues)

## Own clinical dataset: `PatientDetails_Normal.xlsx`

**Sheets:** `Normal` (194 rows), `Abnormal` (101 rows), `Copy of Normal` (41 rows).

### What the loader uses
- Sheet **`Normal` only** (config `sheet`).
- 194 recordings, **103 subjects** (subject = `S_N<k>` prefix of `ID`). Recordings per subject: 1 (73 subjects), 2 (5), 3 (15), 6 (8), 9 (2).
- ID suffixes: `Resting`, `Task1`, and lighting variants `Dim_/Med_/Bright_Task1..3`. Lighting is parsed into a `lighting` subgroup (dim/med/bright/unspecified). This gives us **real** low-light variants (Section 6.4: real data first).
- Skin tone labels present: fair (57), medium fair (72), dark (65). **No "medium dark" rows** in this sheet. Ordinal: fair 0, medium fair 1, medium dark 2, dark 3.
- Age: 5–77 years; 23 recordings in the 60+ bin, 4 under 18.
- `HEALTH ISSUES`: free text; 4 recordings flagged by the default keywords (palpitations, heart problem, cardiac, DCM). The keyword list is in `configs/offline_eval.yaml`. **Team: review it.**
- `Video Link` and `NAME` are empty in `Normal` and are dropped on load anyway.

### Issues found (please check)
1. **Privacy: the sheet `Copy of Normal` is NOT masked.** It contains patient names and Google Drive links to the videos. The loader never reads it, but the workbook as a whole should not be shared as "masked". Delete that sheet (or the whole copy) from the shared file.
2. **`Abnormal` sheet is not loadable as is.** All 101 IDs are `S_AB1_Resting` (copy-paste error), so recordings cannot be told apart or grouped by subject. The gender column has no header (`Unnamed: 3`), the temperature header is `TEM(F)` instead of `TEMP(F)`, and columns 17–21 contain a summary table. Excluded until fixed.
3. Skin tone differs between recordings of the same subject for **S_N60, S_N61** (after normalising spelling). Kept per recording; please confirm the correct label.
4. Spelling variants normalised by the loader: `Task 1`/`Task1`, `Dark `/`Dark`, ward `ICU `/`ICU`, `M-GENERAL`/`M-General`.
5. **No videos yet.** Video files must be named `<ID>.<ext>` (e.g. `S_N12_Dim_Task2.mp4`) and placed anywhere under `datasets.own_clinical.videos` in `configs/local_paths.yaml`. Every recording without a video is listed as `missing_video` in the report.
6. Reference device for `PR` is still unknown (Section 12).
