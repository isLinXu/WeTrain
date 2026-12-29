"""Official text and wearable-sensor datasets for validation of governed LR schedules."""

from __future__ import annotations

import csv
import hashlib
import io
import zipfile

import numpy as np
import torch
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import train_test_split
from torch import nn


def checksum(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def news(root, testing):
    seen = set()

    def read(part):
        path = root / f"wetrain-agnews-{part}.csv"
        expected = {"train": "b1a00f826fdfbd249f79597b59e1dc12", "test": "d52ea96a97a2d943681189a97654912d"}
        if checksum(path, "md5") != expected[part]:
            raise ValueError(f"Unexpected torchtext AG_NEWS checksum for {part}")
        texts, labels = [], []
        with path.open(newline="", encoding="utf-8") as f:
            for label, title, body in csv.reader(f):
                text = " ".join((title + " " + body).lower().split())
                if text not in seen:
                    texts.append(text)
                    labels.append(int(label) - 1)
                    seen.add(text)
        return texts, np.array(labels)

    def encode(texts, labels):
        vectorizer = HashingVectorizer(n_features=2048, ngram_range=(1, 2), dtype=np.float32)
        matrix = vectorizer.transform(texts)
        x = torch.empty((len(labels), 2048), device="cuda")
        for start in range(0, len(labels), 2048):
            x[start : start + 2048] = torch.from_numpy(matrix[start : start + 2048].toarray())
        return x, torch.from_numpy(labels).cuda()

    texts, labels = read("train")
    x, y = encode(texts, labels)
    fit, reserve = train_test_split(np.arange(len(y)), test_size=0.2, stratify=labels, random_state=20261120)
    dev, qual = train_test_split(reserve, test_size=0.5, stratify=labels[reserve], random_state=20261120)
    parts = [(x[i], y[i]) for i in (fit, dev, qual)]
    test = encode(*read("test")) if testing else None
    units = np.arange(len(test[1])) if testing else None
    meta = dict(
        split_sha256=hashlib.sha256(np.concatenate([fit, dev, qual]).astype("<i8").tobytes()).hexdigest(),
        train_removed=120000 - len(y),
        test_removed=7600 - len(test[1]) if testing else None,
    )
    return (*parts, test), units, meta


def har(root, testing, *, swap_panels=False):
    path = root / "wetrain-uci-har.zip"
    archive_hash = checksum(path, "sha256")
    if archive_hash not in {
        "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
        "2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0",
    }:
        raise ValueError("HAR archive differs from the pinned UCI release")
    with zipfile.ZipFile(path) as outer:
        inner = next((name for name in outer.namelist() if name.endswith("UCI HAR Dataset.zip")), None)
        with zipfile.ZipFile(io.BytesIO(outer.read(inner)) if inner else path) as data:
            prefix = "UCI HAR Dataset/"

            def read(part):
                def array(name, dtype):
                    with data.open(prefix + part + "/" + name) as f:
                        return np.loadtxt(f, dtype=dtype)

                sensors = ["body_acc", "body_gyro", "total_acc"]
                x = np.stack(
                    [
                        array(f"Inertial Signals/{sensor}_{axis}_{part}.txt", np.float32)
                        for sensor in sensors
                        for axis in "xyz"
                    ],
                    axis=1,
                )
                y = array(f"y_{part}.txt", np.int64) - 1
                subjects = array(f"subject_{part}.txt", np.int64)
                return x, y, subjects

            x, y, subjects = read("train")
            groups = np.random.default_rng(20261120).permutation(np.unique(subjects))
            assert len(groups) == 21 and x.shape == (7352, 9, 128)
            qual_ids, dev_ids, fit_ids = groups[:3], groups[3:6], groups[6:]
            if swap_panels:
                qual_ids, dev_ids = dev_ids, qual_ids
            ids = [np.isin(subjects, group) for group in (fit_ids, dev_ids, qual_ids)]
            avg = x[ids[0]].mean(axis=(0, 2), keepdims=True)
            sd = x[ids[0]].std(axis=(0, 2), keepdims=True)

            def encode(features, labels):
                return torch.from_numpy((features - avg) / sd).cuda(), torch.from_numpy(labels).cuda()

            parts = [encode(x[i], y[i]) for i in ids]
            test = units = None
            if testing:
                xt, yt, units = read("test")
                assert xt.shape == (2947, 9, 128) and not set(units) & set(subjects) and len(set(units)) == 9
                test = encode(xt, yt)
    return (
        (*parts, test),
        units,
        dict(
            archive_sha256=archive_hash,
            fit_ids=fit_ids.tolist(),
            dev_ids=dev_ids.tolist(),
            qualification_ids=qual_ids.tolist(),
        ),
    )


def model(task):
    if task == "news":
        return nn.Sequential(nn.Linear(2048, 128), nn.ReLU(), nn.Linear(128, 4))
    return nn.Sequential(
        nn.Conv1d(9, 32, 7, stride=2, padding=3),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.Conv1d(32, 64, 5, stride=2, padding=2),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.AvgPool1d(4),
        nn.Flatten(),
        nn.Linear(512, 64),
        nn.ReLU(),
        nn.Linear(64, 6),
    )
