"""Compare the original pre-CV ICA data with ICA fitted on training folds.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


BANDS = ((0.5, 4), (4, 8), (8, 13), (13, 30), (30, 50))
PARTITIONS = ("train", "validation", "test")
ICA_ARMS = ("ICA_before_cross_validation", "training_fold_ICA")


@dataclass
class Participant:
    path: Path
    eeg: np.ndarray
    hbo: np.ndarray
    hbr: np.ndarray
    label: np.ndarray
    eeg_fs: float
    fnirs_fs: float
    channel_names: tuple
    trial_ids: np.ndarray | None


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def labels(array, n):
    array = np.asarray(array)
    if array.shape in ((1, n), (n, 1)):
        array = array.reshape(n)
    elif array.shape == (n, 2):
        array = array.argmax(axis=1)
    elif array.shape == (2, n):
        array = array.argmax(axis=0)
    if array.shape != (n,) or not np.isin(array, (0, 1)).all():
        raise ValueError("label must contain one binary class (0 or 1) per trial")
    return array.astype(np.int64)


def read_ids(file, n):
    if "trial_ids" not in file:
        return None
    ids = file["trial_ids"].astype(str)
    if ids.shape != (n,) or len(np.unique(ids)) != n:
        raise ValueError("trial_ids must uniquely identify the original trial order")
    return ids


def load_participants(directory):
    participants = {}
    for path in sorted(directory.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            eeg = data["eeg"]
            hbo, hbr = data["hbo"], data["hbr"]
            if eeg.ndim != 3 or hbo.ndim != 3 or hbo.shape != hbr.shape or len(eeg) != len(hbo):
                raise ValueError(f"Unmatched trial arrays in {path}")
            names = tuple(data["eeg_ch_names"].astype(str))
            if len(names) != eeg.shape[1] or len(set(names)) != len(names):
                raise ValueError(f"Missing or duplicate EEG channel names in {path}")
            eeg_fs, fnirs_fs = float(data["eeg_fs"].item()), float(data["fnirs_fs"].item())
            if not np.isfinite([eeg_fs, fnirs_fs]).all() or eeg_fs <= 2 * BANDS[-1][1] or fnirs_fs <= 0:
                raise ValueError(f"EEG sampling must support the 50 Hz band edge in {path}")
            for signal in (eeg, hbo, hbr):
                if not np.isfinite(signal).all():
                    raise ValueError(f"Non-finite signal values in {path}")
            participants[path.stem] = Participant(
                path, eeg, hbo, hbr, labels(data["label"], len(eeg)),
                eeg_fs, fnirs_fs, names, read_ids(data, len(eeg)),
            )
    if not participants:
        raise ValueError(f"No participant NPZ files in {directory}")
    layouts = {(p.channel_names, p.eeg_fs, p.fnirs_fs, p.eeg.shape[1:], p.hbo.shape[1:])
               for p in participants.values()}
    if len(layouts) != 1:
        raise ValueError("Run one task at a time with identical channel order, epoch lengths and sampling rates")
    return participants


def generated_folds(participants, protocol, seed, n_splits):
    from sklearn.model_selection import KFold, train_test_split

    if protocol == "intra_subject":
        for name, participant in participants.items():
            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for number, (development, test) in enumerate(splitter.split(participant.label), 1):
                train, validation = train_test_split(
                    development, test_size=0.2, random_state=seed + number,
                    stratify=participant.label[development],
                )
                yield {"id": f"{name}__fold_{number:02d}", "test_subject": name, **{
                    kind: {name: indices.tolist()}
                    for kind, indices in zip(PARTITIONS, (train, validation, test))
                }}
    else:
        subjects = list(participants)
        if len(subjects) < 3:
            raise ValueError("LOSO requires distinct training, validation and test participants")
        for number, test in enumerate(subjects, 1):
            development = [subject for subject in subjects if subject != test]
            validation = str(np.random.default_rng(seed + number).choice(development))
            train = [subject for subject in development if subject != validation]
            yield {"id": f"held_out__{test}", "test_subject": test, **{
                kind: {subject: list(range(len(participants[subject].label))) for subject in selection}
                for kind, selection in zip(PARTITIONS, (train, [validation], [test]))
            }}


def validate_folds(folds, participants, protocol):
    tested = Counter()
    fold_ids = set()
    all_trials = {(subject, trial) for subject, p in participants.items() for trial in range(len(p.label))}
    for fold in folds:
        fold_id = fold["id"]
        if not fold_id or any(char in fold_id for char in '/\\:') or fold_id in fold_ids:
            raise ValueError(f"Invalid or duplicate fold ID {fold_id!r}")
        fold_ids.add(fold_id)
        used = set()
        used_subjects = set()
        for kind in PARTITIONS:
            mapping = fold[kind]
            if not mapping or any(not indices for indices in mapping.values()):
                raise ValueError(f"Empty {kind} partition in {fold_id}")
            pairs = [(subject, index) for subject, indices in mapping.items() for index in indices]
            current = set(pairs)
            if len(current) != len(pairs) or current & used or current - all_trials:
                raise ValueError(f"Duplicate, overlapping or unknown trial in {fold_id}")
            if protocol == "inter_subject" and used_subjects.intersection(mapping):
                raise ValueError(f"Overlapping participants in LOSO fold {fold_id}")
            used_subjects.update(mapping)
            used.update(current)
            if kind == "test":
                if set(mapping) != {fold["test_subject"]}:
                    raise ValueError(f"Expected one named test participant in {fold_id}")
                tested.update(current)
        expected = (all_trials if protocol == "inter_subject"
                    else {pair for pair in all_trials if pair[0] == fold["test_subject"]})
        if used != expected:
            raise ValueError(f"Incomplete or invalid split in {fold_id}")
    if set(tested) != all_trials or any(count != 1 for count in tested.values()):
        raise ValueError("Each input trial must occur in exactly one test partition")


def collect(participants, partition, field):
    return np.concatenate([getattr(participants[name], field)[indices]
                           for name, indices in partition.items()])


def eeg_epochs(eeg, info):
    import mne

    return mne.EpochsArray(eeg, info, baseline=None, verbose=False)


def mne_info(participants):
    import mne

    first = next(iter(participants.values()))
    info = mne.create_info(list(first.channel_names), first.eeg_fs, ch_types="eeg")
    info.set_montage("standard_1005", on_missing="ignore")
    return info


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(args, participants):
    import mne

    if args.fit_dir.exists() and any(args.fit_dir.iterdir()):
        raise ValueError("Choose an empty --fit-dir to preserve previous fits and review records")
    if args.splits:
        saved = json.loads(args.splits.read_text(encoding="utf-8-sig"))
        if saved.get("task") != args.task or saved.get("protocol") != args.protocol:
            raise ValueError("Split manifest task or protocol does not match this experiment")
        folds = saved["folds"]
    else:
        folds = list(generated_folds(participants, args.protocol, args.seed, args.n_splits))
    validate_folds(folds, participants, args.protocol)
    args.fit_dir.mkdir(parents=True, exist_ok=True)
    info = mne_info(participants)
    review = []
    for index, fold in enumerate(folds, 1):
        print(f"Fitting training EEG only for {fold['id']}", flush=True)
        train_eeg = collect(participants, fold["train"], "eeg")
        epochs = eeg_epochs(train_eeg, info)
        del train_eeg
        if args.fit_highpass:
            epochs.filter(args.fit_highpass, None, method="fir", verbose=False)
        ica = mne.preprocessing.ICA(n_components=args.n_components, method="fastica",
                                    random_state=args.ica_seed, max_iter=args.max_iter)
        ica.fit(epochs, verbose=False)
        path = args.fit_dir / f"fit_{index:04d}-ica.fif"
        ica.save(path)
        fold["fit_file"] = path.name
        fold["fit_sha256"] = sha256(path)
        fold["fit_iterations"] = int(ica.n_iter_)
        review.append({"fold_id": fold["id"], "fit_sha256": fold["fit_sha256"],
                       "components": "", "criteria": ""})
    manifest = {
        "task": args.task, "protocol": args.protocol, "seed": args.seed, "folds": folds,
        "inputs": {name: sha256(p.path) for name, p in participants.items()},
        "ica": {"method": "fastica", "n_components": args.n_components,
                "random_state": args.ica_seed, "max_iter": args.max_iter,
                "fit_highpass_hz": args.fit_highpass, "fit_highpass_design": "MNE default FIR",
                "mne_version": mne.__version__},
    }
    (args.fit_dir / "splits_and_fits.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_csv(args.fit_dir / "exclusions_to_review.csv", review)


def read_fits(directory, participants):
    manifest = json.loads((directory / "splits_and_fits.json").read_text(encoding="utf-8"))
    actual = {name: sha256(p.path) for name, p in participants.items()}
    if actual != manifest["inputs"]:
        raise ValueError("The pre-ICA input files differ from the files used for fitting")
    validate_folds(manifest["folds"], participants, manifest["protocol"])
    for fold in manifest["folds"]:
        path = directory / fold["fit_file"]
        if sha256(path) != fold["fit_sha256"]:
            raise ValueError(f"Saved ICA fit changed for {fold['id']}")
    return manifest


def load_exclusions(path, folds):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = list(csv.DictReader(stream))
    reviewed = {}
    for row in table:
        fold_id = row["fold_id"]
        if fold_id in reviewed or not row["criteria"].strip():
            raise ValueError(f"Duplicate fold or missing exclusion criteria for {fold_id}")
        components = json.loads(row["components"])
        if not isinstance(components, list) or any(type(item) is not int or item < 0 for item in components):
            raise ValueError(f"Invalid zero-based component indices for {fold_id}")
        if len(set(components)) != len(components):
            raise ValueError(f"Duplicate component index in {fold_id}")
        reviewed[fold_id] = {**row, "components": components}
    if set(reviewed) != {fold["id"] for fold in folds}:
        raise ValueError("Supply one manual exclusion record for every fold")
    for fold in folds:
        if reviewed[fold["id"]]["fit_sha256"] != fold["fit_sha256"]:
            raise ValueError(f"Exclusions belong to a different fitted ICA object for {fold['id']}")
    return reviewed


def read_reference(directory, participants):
    reference = {}
    for name, p in participants.items():
        path = directory / p.path.name
        with np.load(path, allow_pickle=False) as archive:
            eeg = archive["eeg_5bands"]
            if eeg.shape != (len(p.eeg), len(BANDS), *p.eeg.shape[1:]) or not np.isfinite(eeg).all():
                raise ValueError(f"Unexpected original EEG shape or values in {path}")
            for field in ("eeg_fs", "fnirs_fs"):
                if field in archive and float(archive[field].item()) != getattr(p, field):
                    raise ValueError(f"Sampling rates do not match in {path}")
            if not np.array_equal(labels(archive["label"], len(eeg)), p.label):
                raise ValueError(f"Original and pre-ICA labels do not match in {path}")
            for field in ("hbo", "hbr"):
                if not np.array_equal(archive[field], getattr(p, field)):
                    raise ValueError(f"Original and pre-ICA {field} arrays do not match in {path}")
            if "eeg_ch_names" in archive and tuple(archive["eeg_ch_names"].astype(str)) != p.channel_names:
                raise ValueError(f"Original and pre-ICA EEG channel order does not match in {path}")
            ids = read_ids(archive, len(eeg))
            if not np.array_equal(ids, p.trial_ids):
                raise ValueError(f"Original and pre-ICA trial IDs do not match in {path}")
            reference[name] = (path, eeg)
    return reference


def load_model_code(path):
    spec = importlib.util.spec_from_file_location("mafinet_model", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import model code from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    required = ("Trainer", "sliding_windows_dual", "set_seed", "device")
    missing = [name for name in required if not hasattr(module, name)]
    model_class = getattr(module, "MAFINet", getattr(module, "FB_IIMCNet", None))
    dataset_class = getattr(module, "MAFINetDataset", getattr(module, "FB_IIMCNetDataset", None))
    if missing or model_class is None or dataset_class is None:
        raise ValueError("Model file must expose MAFINet/MAFINetDataset or FB_IIMCNet/FB_IIMCNetDataset "
                         "and the Trainer, sliding_windows_dual, set_seed, and device interfaces")
    return module, model_class, dataset_class


def filter_bands(eeg, fs, order):
    from scipy.signal import butter, sosfiltfilt

    return np.stack([
        sosfiltfilt(butter(order, band, btype="bandpass", fs=fs, output="sos"), eeg, axis=-1)
        for band in BANDS
    ], axis=1).astype(np.float32)


def foldwise_eeg(participants, partition, kind, application, fit, excluded, info, fs, bandpass_order):
    eeg = collect(participants, partition, "eeg")
    if (kind == "train" or application == "all-partitions") and excluded:
        epochs = eeg_epochs(eeg, info)
        eeg = fit.apply(epochs, exclude=excluded, verbose=False).get_data(copy=False)
    return filter_bands(eeg, fs, bandpass_order)


def fit_using_validation(trainer, train_loader, validation_loader, epochs):
    if hasattr(trainer, "fit"):
        trainer.fit(train_loader, validation_loader, epochs)
        return
    best_acc, best_state, wait = -np.inf, None, 0
    for _ in range(epochs):
        trainer.train_epoch(train_loader)
        val_acc = trainer.evaluate(validation_loader)["class_acc"]
        trainer.scheduler.step(val_acc)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {key: value.detach().cpu().clone() for key, value in trainer.model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if wait >= 20:
            break
    trainer.model.load_state_dict(best_state)


def train_test(args, model_code, participants, fold, make_eeg):
    from torch.utils.data import DataLoader

    model, model_class, dataset_class = model_code
    first = next(iter(participants.values()))
    eeg_channels = ((len(first.channel_names) + 2) // 3) * 3
    model.set_seed(args.seed)
    loaders = []
    for kind in PARTITIONS:
        partition = fold[kind]
        eeg, hbo, hbr, n = model.sliding_windows_dual(
            make_eeg(partition, kind), collect(participants, partition, "hbo"),
            collect(participants, partition, "hbr"), eeg_fs=first.eeg_fs, fnirs_fs=first.fnirs_fs,
            win_sec=args.window_sec, step_sec=args.step_sec, max_windows=args.max_windows,
        )
        if not n:
            raise ValueError(f"No windows in {kind} for {fold['id']}")
        dataset = dataset_class(
            eeg.reshape(-1, *eeg.shape[2:]), hbo.reshape(-1, *hbo.shape[2:]),
            hbr.reshape(-1, *hbr.shape[2:]), np.repeat(collect(participants, partition, "label"), n),
            target_eeg_channels=eeg_channels,
        )
        loaders.append(DataLoader(dataset, batch_size=args.batch_size, shuffle=kind == "train",
                                  num_workers=0, pin_memory=model.device.type == "cuda"))
    network = model_class(e_ch=eeg_channels, f_ch=first.hbo.shape[1], num_classes=2)
    trainer = model.Trainer(network, lr=args.lr, weight_decay=args.weight_decay, device=model.device)
    fit_using_validation(trainer, loaders[0], loaders[1], args.epochs)
    return trainer.evaluate(loaders[2])


def compare(args, participants):
    import mne

    manifest = read_fits(args.fit_dir, participants)
    folds = manifest["folds"]
    exclusions = load_exclusions(args.exclusions, folds)
    reference = read_reference(args.reference_dir, participants)
    info = mne_info(participants)
    first = next(iter(participants.values()))
    model_code = load_model_code(args.model_file)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise ValueError("Choose an empty --out-dir to keep experiment outputs together")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "task": manifest["task"], "protocol": manifest["protocol"], "training_seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "weight_decay": args.weight_decay, "window_sec": args.window_sec, "step_sec": args.step_sec,
        "max_windows": args.max_windows, "eeg_bands_hz": BANDS, "bandpass_order": args.bandpass_order,
        "ica_application": args.ica_application,
        "model_sha256": sha256(args.model_file), "splits_sha256": sha256(args.fit_dir / "splits_and_fits.json"),
        "exclusions_sha256": sha256(args.exclusions), "sd_ddof": args.sd_ddof,
        "reference_files": {subject: sha256(path) for subject, (path, _) in reference.items()},
    }
    (args.out_dir / "configuration.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows = []
    for fold in folds:
        fit = mne.preprocessing.read_ica(args.fit_dir / fold["fit_file"], verbose=False)
        selected = exclusions[fold["id"]]["components"]
        if any(component >= fit.n_components_ for component in selected):
            raise ValueError(f"ICA component out of range for {fold['id']}")

        def reference_eeg(partition, _kind):
            return np.concatenate([reference[name][1][indices] for name, indices in partition.items()])

        def training_fold_eeg(partition, kind):
            return foldwise_eeg(
                participants, partition, kind, args.ica_application, fit, selected,
                info, first.eeg_fs, args.bandpass_order,
            )

        for arm, make_eeg in zip(ICA_ARMS, (reference_eeg, training_fold_eeg)):
            results = train_test(args, model_code, participants, fold, make_eeg)
            rows.append({"task": manifest["task"], "protocol": manifest["protocol"],
                         "participant": fold["test_subject"], "fold_id": fold["id"], "arm": arm,
                         "accuracy_pct": 100 * results["class_acc"], "f1_pct": 100 * results["class_f1"],
                         "ica_application": args.ica_application if arm == ICA_ARMS[1] else "original",
                         "excluded_components": json.dumps(selected) if arm == ICA_ARMS[1] else "",
                         "exclusion_criteria": exclusions[fold["id"]]["criteria"] if arm == ICA_ARMS[1] else ""})
        write_csv(args.out_dir / "fold_scores.csv", rows)
    subject_scores = []
    summary = []
    for arm in ICA_ARMS:
        accuracies = []
        for participant in participants:
            scores = [row for row in rows if row["arm"] == arm and row["participant"] == participant]
            accuracy = float(np.mean([score["accuracy_pct"] for score in scores]))
            accuracies.append(accuracy)
            subject_scores.append({"task": manifest["task"], "protocol": manifest["protocol"],
                                   "participant": participant, "arm": arm, "accuracy_pct": accuracy})
        if len(accuracies) <= args.sd_ddof:
            raise ValueError("Too few participants for the requested standard deviation")
        summary.append({"task": manifest["task"], "protocol": manifest["protocol"], "arm": arm,
                        "n_participants": len(accuracies), "mean_accuracy_pct": np.mean(accuracies),
                        "sd_accuracy_pct": np.std(accuracies, ddof=args.sd_ddof)})
    write_csv(args.out_dir / "participant_scores.csv", subject_scores)
    write_csv(args.out_dir / "figure11_data.csv", summary)


def inspect_fold(args, participants):
    import matplotlib.pyplot as plt
    import mne

    manifest = read_fits(args.fit_dir, participants)
    fold = next((fold for fold in manifest["folds"] if fold["id"] == args.fold_id), None)
    if fold is None:
        raise ValueError(f"Unknown fold {args.fold_id}")
    eeg = collect(participants, fold["train"], "eeg")[:args.n_trials]
    fit = mne.preprocessing.read_ica(args.fit_dir / fold["fit_file"], verbose=False)
    epochs = eeg_epochs(eeg, mne_info(participants))
    fit.plot_components(show=False)
    fit.plot_sources(epochs, show=False)
    plt.show(block=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit_parser = sub.add_parser("prepare", help="Fit ICA on training EEG and export the review sheet")
    inspect_parser = sub.add_parser("inspect", help="Plot ICA components and training-only source traces")
    compare_parser = sub.add_parser("compare", help="Compare original and fold-wise ICA and export Figure 11 data")
    for command in (fit_parser, inspect_parser, compare_parser):
        command.add_argument("--pre-ica-dir", required=True, type=Path)
        command.add_argument("--fit-dir", required=True, type=Path)
    fit_parser.add_argument("--task", required=True, choices=("MI", "MA", "WG"))
    fit_parser.add_argument("--protocol", required=True, choices=("intra_subject", "inter_subject"))
    fit_parser.add_argument("--splits", type=Path, help="Existing JSON manifest to preserve exact trial indices")
    fit_parser.add_argument("--seed", type=int, default=929)
    fit_parser.add_argument("--n-splits", type=int, default=10)
    fit_parser.add_argument("--n-components", type=int, default=20)
    fit_parser.add_argument("--ica-seed", type=int, default=42)
    fit_parser.add_argument("--max-iter", type=int, default=1000)
    fit_parser.add_argument("--fit-highpass", type=float, default=1.0,
                            help="Fit-only high-pass in Hz, or 0 if the inputs already meet the fitting specification")
    inspect_parser.add_argument("--fold-id", required=True)
    inspect_parser.add_argument("--n-trials", type=int, default=5)
    for name in ("reference-dir", "exclusions", "model-file", "out-dir"):
        compare_parser.add_argument(f"--{name}", required=True, type=Path)
    compare_parser.add_argument("--seed", type=int, default=929)
    compare_parser.add_argument("--epochs", type=int, default=300)
    compare_parser.add_argument("--batch-size", type=int, default=16)
    compare_parser.add_argument("--lr", type=float, default=1e-3)
    compare_parser.add_argument("--weight-decay", type=float, default=1e-4)
    compare_parser.add_argument("--window-sec", type=float, default=10)
    compare_parser.add_argument("--step-sec", type=float, default=0.5)
    compare_parser.add_argument("--max-windows", type=int, default=5)
    compare_parser.add_argument("--bandpass-order", type=int, default=4)
    compare_parser.add_argument("--ica-application", choices=("train-only", "all-partitions"),
                                default="train-only",
                                help="Apply ICA to training only, or use the fixed training-fitted transform on all partitions.")
    compare_parser.add_argument("--sd-ddof", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    if args.command == "compare" and min(args.epochs, args.batch_size, args.max_windows) < 1:
        parser.error("--epochs, --batch-size, and --max-windows must be positive")
    participants = load_participants(args.pre_ica_dir)
    {"prepare": prepare, "inspect": inspect_fold, "compare": compare}[args.command](args, participants)


if __name__ == "__main__":
    main()
