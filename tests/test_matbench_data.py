#!/usr/bin/env python3
"""Fold-definition tests for scripts/matbench_data.py (no matbench pkg).

Expected values are pinned from the official protocol:
KFold(n_splits=5, shuffle=True, random_state=18012019) over dataset rows
in file order (materialsproject/matbench scripts/mvb01_generate_validation.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from matbench_data import (  # noqa: E402
    TASKS,
    _download_request,
    fold_indices,
    sample_ids,
)


def test_download_request_has_browser_user_agent():
    # ml.materialsproject.org returns 403 without a browser-like UA.
    req = _download_request(TASKS["matbench_mp_e_form"]["url"])
    ua = req.get_header("User-agent")
    assert ua and "Mozilla/5.0" in ua


def test_mp_e_form_fold_sizes_and_heads():
    splits = fold_indices(TASKS["matbench_mp_e_form"]["num_entries"])
    assert [(len(tr), len(te)) for tr, te in splits] == [
        (106201, 26551), (106201, 26551), (106202, 26550),
        (106202, 26550), (106202, 26550),
    ]
    # test = shuffled segment order; train = ascending complement
    assert splits[0][1][:5].tolist() == [121161, 44450, 59656, 96657, 13131]
    train0 = splits[0][0]
    assert (train0[:-1] < train0[1:]).all()


def test_mp_gap_fold_sizes_and_heads():
    splits = fold_indices(TASKS["matbench_mp_gap"]["num_entries"])
    assert [(len(tr), len(te)) for tr, te in splits] == [
        (84890, 21223), (84890, 21223), (84890, 21223),
        (84891, 21222), (84891, 21222),
    ]
    assert splits[0][1][:5].tolist() == [14301, 21841, 96639, 100873, 83193]


def test_folds_partition_dataset():
    for meta in TASKS.values():
        n = meta["num_entries"]
        seen = []
        for train, test in fold_indices(n):
            assert len(set(train.tolist()) & set(test.tolist())) == 0
            seen.extend(test.tolist())
        assert sorted(seen) == list(range(n))


def test_sample_ids():
    ids = sample_ids("matbench_mp_e_form", 132752)
    assert ids[0] == "mb-mp-e-form-000001"
    assert ids[-1] == "mb-mp-e-form-132752"
    assert sample_ids("matbench_mp_gap", 106113)[0] == "mb-mp-gap-000001"


if __name__ == "__main__":
    test_download_request_has_browser_user_agent()
    test_mp_e_form_fold_sizes_and_heads()
    test_mp_gap_fold_sizes_and_heads()
    test_folds_partition_dataset()
    test_sample_ids()
    print("test_matbench_data: OK")
