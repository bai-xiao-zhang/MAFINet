"""
data_partition.py
  - Intra-subject: 10-fold KFold on complete trials (before windowing),
    with 20% of the training folds held out for validation (stratified).
  - Inter-subject (LOSO): Leave-One-Subject-Out; one training subject is
    randomly selected as validation for each fold.
"""
import os
import glob
import numpy as np
from sklearn.model_selection import KFold, LeaveOneOut, train_test_split

SEED = 929
EEG_FS = 200
FNIRS_FS = 10
WIN_SEC = 10.0
TOTAL_TRIAL_TIME = 12.0
TARGET_WINDOWS = 5
STEP_SEC = (TOTAL_TRIAL_TIME - WIN_SEC) / (TARGET_WINDOWS - 1)  # 0.5 s
N_SPLITS = 10
VAL_RATIO = 0.2

def load_trial_labels(npz_path):
    with np.load(npz_path, allow_pickle=True) as d:
        label = np.asarray(d["label"])
        n_trials = np.asarray(d["eeg_5bands"]).shape[0]
        if label.ndim == 2:
            if label.shape[0] == n_trials and label.shape[1] == 2:
                label = np.argmax(label, axis=1)
            elif label.shape[1] == n_trials and label.shape[0] == 2:
                label = np.argmax(label, axis=0)
            else:
                label = np.argmax(label, axis=1 if label.shape[0] == n_trials else 0)
        return label.astype(np.int64)

def intra_subject_splits(npz_path, seed=SEED, n_splits=N_SPLITS):
    labels = load_trial_labels(npz_path)
    n_trials = len(labels)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = []
    for fold, (outer_train_idx, test_idx) in enumerate(kf.split(np.arange(n_trials)), start=1):
        train_idx, val_idx = train_test_split(
            outer_train_idx,
            test_size=VAL_RATIO,
            random_state=seed + fold,
            stratify=labels[outer_train_idx],
        )
        splits.append({
            "fold": fold,
            "train_trials": train_idx,
            "val_trials": val_idx,
            "test_trials": test_idx,
            # After trial-level split, windows are generated per trial and all
            # 5 windows of a trial remain in the same subset.
            "win_sec": WIN_SEC,
            "step_sec": STEP_SEC,
            "max_windows": TARGET_WINDOWS,
            "eeg_fs": EEG_FS,
            "fnirs_fs": FNIRS_FS,
        })
    return splits

def loso_splits(npz_files, seed=SEED):
    subjects = [os.path.basename(p) for p in npz_files]
    loo = LeaveOneOut()
    splits = []
    for fold, (outer_train_idx, test_idx) in enumerate(loo.split(subjects), start=1):
        rng = np.random.default_rng(seed + fold)
        val_idx = rng.choice(outer_train_idx, size=1, replace=False)
        train_idx = outer_train_idx[outer_train_idx != val_idx[0]]
        splits.append({
            "fold": fold,
            "train_subjects": [subjects[i] for i in train_idx],
            "val_subject": subjects[val_idx[0]],
            "test_subject": subjects[test_idx[0]],
            "win_sec": WIN_SEC,
            "step_sec": STEP_SEC,
            "max_windows": TARGET_WINDOWS,
            "eeg_fs": EEG_FS,
            "fnirs_fs": FNIRS_FS,
        })
    return splits

if __name__ == "__main__":
    input_dir = r"path/to/npz"
    files = sorted(glob.glob(os.path.join(input_dir, "*.npz")))
    if not files:
        raise FileNotFoundError(input_dir)

    # Example: intra-subject splits for the first subject
    print("Intra-subject splits for", os.path.basename(files[0]))
    for s in intra_subject_splits(files[0]):
        print(s["fold"], len(s["train_trials"]), len(s["val_trials"]), len(s["test_trials"]))

    print("\nLOSO splits")
    for s in loso_splits(files):
        print(s["fold"], s["val_subject"], s["test_subject"], len(s["train_subjects"]))
