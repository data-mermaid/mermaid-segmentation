"""Offline tests for SourceProgress, the saved state of one source's partial download."""

from __future__ import annotations

import json

from coralnet_scraper.progress import SourceProgress, Stage

_STATE_KEY = ("b", "p/s1/_partial/state.json")


def _load(fake_s3, total: int) -> SourceProgress:
    return SourceProgress.load(fake_s3, "b", "p", 1, total)


def _partial_keys(fake_s3) -> set[str]:
    return {key for _, key in fake_s3.objects if key.startswith("p/s1/_partial/")}


def test_a_finished_stage_is_done_after_reloading(fake_s3):
    _load(fake_s3, 7).finish(Stage.WALK)

    reloaded = _load(fake_s3, 7)

    assert reloaded.is_done(Stage.WALK)
    assert not reloaded.is_done(Stage.EXPORT)
    state = json.loads(fake_s3.objects[_STATE_KEY])
    assert state["stages"] == ["walk"]
    assert state["total_images"] == 7


def test_loading_with_another_total_starts_over(fake_s3):
    fake_s3.put("b", _STATE_KEY[1], b'{"total_images": 7, "stages": ["metadata"]}')
    fake_s3.put("b", "p/s1/_partial/walk.json", b"{}")

    progress = _load(fake_s3, 9)

    assert progress.total_images == 9
    assert not progress.is_done(Stage.METADATA)
    assert _partial_keys(fake_s3) == {_STATE_KEY[1]}


def test_reset_drops_the_stages_and_the_other_partial_files(fake_s3):
    progress = _load(fake_s3, 7)
    progress.finish(Stage.METADATA)
    fake_s3.put("b", "p/s1/_partial/walk.json", b"{}")

    progress.reset(9)

    assert progress.total_images == 9
    assert not progress.is_done(Stage.METADATA)
    assert _partial_keys(fake_s3) == {_STATE_KEY[1]}
    state = json.loads(fake_s3.objects[_STATE_KEY])
    assert (state["total_images"], state["stages"]) == (9, [])
