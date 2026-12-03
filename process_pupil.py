import glob
import os
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.ndimage import binary_dilation
from scipy.signal import butter, filtfilt

# ==================== PATHS & SETTINGS ====================
NONFMRI_DIR = r"C:\Users\dmcca\Downloads\nonfmri"
PER_SECOND_CSV = "g1_per_second_9games.csv"
CLEAN_DIR = os.path.join("data", "cleaned")
PROC_DIR = os.path.join("data", "processed")

SUBJECTS = ["7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20"]
RAW_HZ = 1000
TARGET_HZ = 20
DECIM = RAW_HZ // TARGET_HZ  # 50
BLINK_PAD_MS = 75            # pad 75 ms before/after blinks
WINDOW_S = 5
STEP_S = 1

BACKUP_LENGTHS = {1: 374, 2: 411, 3: 442, 4: 413, 5: 376, 6: 329, 7: 346, 8: 453, 9: 354}
# ==========================================================


def load_game_metadata():
    if os.path.exists(PER_SECOND_CSV):
        df = pd.read_csv(PER_SECOND_CSV)
        lengths = df.groupby("game")["time_s"].max().add(1).astype(int).to_dict()
        lum = {
            int(g): grp.sort_values("time_s")["luminance"].to_numpy(dtype=np.float64)
            for g, grp in df.groupby("game")
        }
        print(f"Loaded {PER_SECOND_CSV} (brightness regression ENABLED).")
        return lengths, lum
    print(f"WARNING: {PER_SECOND_CSV} not found in current folder; using backup lengths without brightness regression.")
    return BACKUP_LENGTHS, None


def parse_asc_pupil(asc_path, target_len_ms):
    """Parse 1000 Hz pupil area from EyeLink .asc starting at SYNCTIME (or first sample)."""
    sync_ts = None
    timestamps = []
    pupils = []

    with open(asc_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("MSG") and "SYNCTIME" in line:
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    sync_ts = int(parts[1])
            elif line and line[0].isdigit():
                parts = line.split()
                if len(parts) >= 4:
                    ts = int(parts[0])
                    if sync_ts is not None and ts < sync_ts:
                        continue
                    try:
                        p = float(parts[3])
                    except ValueError:
                        p = 0.0
                    timestamps.append(ts)
                    pupils.append(p)

    pupil_arr = np.array(pupils, dtype=np.float64)

    # Trim or edge-pad tiny (~0.3-0.8s) difference to match exact clip duration in ms
    if len(pupil_arr) >= target_len_ms:
        pupil_arr = pupil_arr[:target_len_ms]
    else:
        pad_width = target_len_ms - len(pupil_arr)
        pupil_arr = np.pad(pupil_arr, (0, pad_width), mode="edge")

    return pupil_arr


def clean_blinks(pupil_1000hz):
    """Mask zeros/dropouts, dilate by BLINK_PAD_MS, and linearly interpolate."""
    bad = ~np.isfinite(pupil_1000hz) | (pupil_1000hz <= 0.0)
    missing_pct = float(bad.mean() * 100.0)

    if bad.all():
        return np.zeros_like(pupil_1000hz), 100.0

    # Dilate mask to remove eyelid closing/opening artifacts
    struct = np.ones(2 * BLINK_PAD_MS + 1, dtype=bool)
    bad_dilated = binary_dilation(bad, structure=struct)
    if bad_dilated.all():
        bad_dilated = bad

    idx = np.arange(len(pupil_1000hz))
    cleaned = np.interp(idx, idx[~bad_dilated], pupil_1000hz[~bad_dilated])
    return cleaned, missing_pct


def lowpass_and_downsample(cleaned_1000hz, target_len_20hz):
    """4 Hz zero-phase Butterworth filter followed by 50x decimation to 20 Hz."""
    nyq = 0.5 * RAW_HZ
    b, a = butter(4, 4.0 / nyq, btype="low")
    filtered = filtfilt(b, a, cleaned_1000hz)
    down = filtered[::DECIM][:target_len_20hz]
    if len(down) < target_len_20hz:
        down = np.pad(down, (0, target_len_20hz - len(down)), mode="edge")
    return down


def regress_out_luminance(trace_20hz, lum_1hz):
    """Interpolate 1 Hz luminance to 20 Hz and return OLS residuals."""
    n_20 = len(trace_20hz)
    t_1hz = np.arange(len(lum_1hz), dtype=np.float64)
    t_20hz = np.arange(n_20, dtype=np.float64) / TARGET_HZ
    lum_20hz = np.interp(t_20hz, t_1hz, lum_1hz)

    X = np.column_stack([np.ones(n_20), lum_20hz])
    beta, _, _, _ = np.linalg.lstsq(X, trace_20hz, rcond=None)
    return trace_20hz - X @ beta


def extract_window_features(trace_20hz):
    """Slide 5s window (100 samples) by 1s (20 samples): [peak_dilation, slope, auc]."""
    win_len = WINDOW_S * TARGET_HZ   # 100
    step_len = STEP_S * TARGET_HZ    # 20
    t_vec = np.arange(win_len, dtype=np.float64) / TARGET_HZ
    t_centered = t_vec - t_vec.mean()
    t_denom = np.sum(t_centered ** 2)

    starts = range(0, len(trace_20hz) - win_len + 1, step_len)
    feats = []
    for s in starts:
        w = trace_20hz[s : s + win_len]
        w_rel = w - w[0]
        peak_dilation = float(np.max(w_rel))
        slope = float(np.dot(t_centered, w - w.mean()) / t_denom)
        auc = float(np.trapezoid(w_rel, dx=1.0 / TARGET_HZ))
        feats.append([peak_dilation, slope, auc])

    return np.array(feats, dtype=np.float32)


def main():
    os.makedirs(CLEAN_DIR, exist_ok=True)
    os.makedirs(PROC_DIR, exist_ok=True)

    lengths_s, lum_dict = load_game_metadata()
    n_subs = len(SUBJECTS)

    cleaned_by_game = {g: np.zeros((n_subs, lengths_s[g] * RAW_HZ), dtype=np.float32) for g in range(1, 10)}
    down_by_game = {g: np.zeros((n_subs, lengths_s[g] * TARGET_HZ), dtype=np.float64) for g in range(1, 10)}
    missing_rows = []

    # Step 1 & 2a: Parse, clean blinks, filter, and downsample to 20 Hz
    for s_idx, sub in enumerate(SUBJECTS):
        sub_dir = os.path.join(NONFMRI_DIR, sub)
        g_o = sio.loadmat(os.path.join(sub_dir, "g_o_m2.mat"), squeeze_me=True)["g_o"]

        for trial_idx, game_id in enumerate(g_o, start=1):
            game_id = int(game_id)
            matches = sorted(glob.glob(os.path.join(sub_dir, f"{sub}_{trial_idx}*.asc")))
            if not matches:
                raise FileNotFoundError(f"Missing .asc for subject {sub}, trial {trial_idx}")

            raw_1000 = parse_asc_pupil(matches[0], lengths_s[game_id] * RAW_HZ)
            clean_1000, miss_pct = clean_blinks(raw_1000)
            cleaned_by_game[game_id][s_idx] = clean_1000.astype(np.float32)
            down_by_game[game_id][s_idx] = lowpass_and_downsample(clean_1000, lengths_s[game_id] * TARGET_HZ)
            missing_rows.append({"subject": sub, "game": game_id, "missing_pct": round(miss_pct, 2)})

    # Step 2b: Normalize (z-score) per subject across all 9 games & regress out luminance
    for s_idx in range(n_subs):
        all_samples = np.concatenate([down_by_game[g][s_idx] for g in range(1, 10)])
        mu = all_samples.mean()
        sd = all_samples.std() if all_samples.std() > 1e-8 else 1.0

        for g in range(1, 10):
            z_trace = (down_by_game[g][s_idx] - mu) / sd
            if lum_dict is not None:
                z_trace = regress_out_luminance(z_trace, lum_dict[g])
            down_by_game[g][s_idx] = z_trace

    # Step 3: Save all deliverables + feature matrices
    np.save(os.path.join(PROC_DIR, "subject_ids.npy"), np.array(SUBJECTS))
    miss_df = pd.DataFrame(missing_rows)
    miss_df.to_csv(os.path.join(PROC_DIR, "missing_rates.csv"), index=False)

    print("\n=== DELIVERABLES SUMMARY ===")
    summary_rows = []
    for g in range(1, 10):
        np.save(os.path.join(CLEAN_DIR, f"cleaned_game{g}.npy"), cleaned_by_game[g])

        pupil_20hz = down_by_game[g].astype(np.float32)
        np.save(os.path.join(PROC_DIR, f"pupil_game{g}.npy"), pupil_20hz)

        feat_list = [extract_window_features(pupil_20hz[s_idx]) for s_idx in range(n_subs)]
        feat_arr = np.stack(feat_list, axis=0)  # (16, n_windows, 3)
        np.save(os.path.join(PROC_DIR, f"features_game{g}.npy"), feat_arr)

        summary_rows.append({
            "game": g,
            "seconds": lengths_s[g],
            "pupil_shape": pupil_20hz.shape,
            "features_shape": feat_arr.shape,
        })

    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("\nMean missing/blink % by subject:")
    print(miss_df.groupby("subject")["missing_pct"].mean().round(1).to_string())


if __name__ == "__main__":
    main()
