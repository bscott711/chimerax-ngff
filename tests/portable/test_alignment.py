"""Channel alignment sidecar (opym.align.sidecar): which file is read, when it is ignored, and the origin shift it gives a channel."""

import json
import os
import sys

import pytest
from cxngff import alignment
from cxngff.ngff import open_image
from opym.align import sidecar
from opym.testing.align import GOLDEN_ALIGNMENT, PRIVATE_PATH_GOLDEN, golden_alignment
from test_ngff import OMERO, flat_scales, make_store, tczyx

# opym's golden sidecar (opym.testing.align, the same one argus-desktop pins); shape adapted to the test store below.
GOLDEN = {**golden_alignment(), "shape_zyx": [9, 20, 17], "reference_label": "GFP 488",
          "moving": [{"channel": 1, "label": "mScarlet 561", "shift_um": [1.7, -0.15, -0.26]}]}


@pytest.fixture(autouse=True)
def _private_home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))  # never read the real ~/.local/share


@pytest.fixture
def store(tmp_path):
    root = str(tmp_path / "viewer" / "cell_dsr.ome.zarr")
    make_store(root, tczyx(), ["0", "1"], flat_scales(2), OMERO, chunks=(1, 1, 4, 8, 8))
    return root


def write(store, data):
    path = str(sidecar.sidecar_path(store))
    with open(path, "w") as f:
        json.dump(data, f)
    return path


def test_no_sidecar_leaves_the_origin_alone(store):
    im = open_image(store)
    assert alignment.apply_to_image(im, store) is None
    assert im.channel_offsets == {} and im.level_origin(0, 1) == im.level_origin(0) == (0.0, 0.0, 0.0)


def test_sidecar_moves_only_the_listed_channel_xyz_order(store):
    write(store, GOLDEN)
    im = open_image(store)
    note = alignment.apply_to_image(im, store)
    assert "phase_xcorr" in note and "mScarlet 561" in note
    assert im.level_origin(0, 0) == (0.0, 0.0, 0.0)  # the reference does not move
    # shift_um is (z, y, x); ChimeraX origin is (x, y, z)
    assert im.level_origin(0, 1) == pytest.approx((-0.26, -0.15, 1.7))
    assert im.level_origin(1, 1) == pytest.approx((-0.26, -0.15, 1.7))  # every level of the channel moves alike


def test_a_disabled_alignment_is_not_read(store):
    write(store, GOLDEN)
    im = open_image(store)
    assert alignment.apply_to_image(im, store, enabled=False) is None and im.channel_offsets == {}
    assert alignment.enabled(False) is False and alignment.enabled(True) is True


@pytest.mark.parametrize("change", [{"shape_zyx": [9, 20, 18]}, {"voxel_um": [0.2] * 3}, {"version": 2},
                                    {"moving": [{"channel": 1, "label": "x", "shift_um": ["a", 0, 0]}]}])
def test_a_sidecar_for_another_store_or_a_broken_one_is_ignored(store, change):
    write(store, {**GOLDEN, **change})
    im = open_image(store)
    note = alignment.apply_to_image(im, store)
    assert im.channel_offsets == {} and "ignored" in note


def test_only_the_file_next_to_the_data_is_read(store, tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "cell_dsr.align.json").write_text(json.dumps(GOLDEN))  # same name, wrong folder: ignored
    args = (store, (17, 20, 9), (0.136,) * 3, "micrometer", 2)
    assert alignment.read_alignment(*args) == ({}, None)
    write(store, GOLDEN)
    assert alignment.read_alignment(*args)[0] == {1: pytest.approx((-0.26, -0.15, 1.7))}
    assert str(sidecar.sidecar_path(store)) == os.path.join(os.path.dirname(os.path.realpath(store)), "cell_dsr.align.json")


def test_units_are_converted_and_unknown_units_refuse(store):
    write(store, {**GOLDEN, "voxel_um": [0.136] * 3})
    # a store in nanometres: 136 nm voxels; the 1.7 um shift is 1700 nm
    off, _ = alignment.read_alignment(store, (17, 20, 9), (136.0,) * 3, "nanometer", 2)
    assert off[1][2] == pytest.approx(1700.0)
    off, note = alignment.read_alignment(store, (17, 20, 9), (0.136,) * 3, "parsec", 2)
    assert off == {} and "ignored" in note


def test_grid_origin_for_a_shifted_channel_reaches_chimerax_grid_data():
    # NGFFGrid passes level_origin(level, c): checked by source so this file needs no ChimeraX.
    src = open(os.path.join(os.path.dirname(alignment.__file__), "grid.py")).read()
    assert "origin=image.level_origin(level, c)" in src


# --- the per-user private file (decision D01) ---

ARGS = ((17, 20, 9), (0.136,) * 3, "micrometer", 2)


@pytest.fixture
def xdg(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    return tmp_path / "xdg"


def write_private(store, data):
    path = str(sidecar.private_sidecar_path(store))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)
    return path


def test_golden_sidecar_is_opyms_and_reads_unchanged(tmp_path):
    path = tmp_path / "x_dsr.align.json"
    path.write_text(json.dumps(GOLDEN_ALIGNMENT))
    assert sidecar.read_alignment(path) == GOLDEN_ALIGNMENT


def test_private_file_path_golden_vector(monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", PRIVATE_PATH_GOLDEN["xdg_data_home"])
    assert str(sidecar.private_sidecar_path(PRIVATE_PATH_GOLDEN["store"])) == PRIVATE_PATH_GOLDEN["path"]


def test_private_file_used_when_nothing_is_beside_the_data(store, xdg):
    write_private(store, {**GOLDEN, "store": os.path.realpath(store)})
    off, note = alignment.read_alignment(store, *ARGS)
    assert off == {1: pytest.approx((-0.26, -0.15, 1.7))}
    assert "private to you" in note and "phase_xcorr" in note and str(sidecar.private_sidecar_path(store)) in note


def test_beside_file_wins_over_the_private_one(store, xdg):
    write(store, {**GOLDEN, "moving": [{"channel": 1, "label": "b", "shift_um": [1.0, 0.0, 0.0]}]})
    write_private(store, {**GOLDEN, "store": os.path.realpath(store)})
    off, note = alignment.read_alignment(store, *ARGS)
    assert off == {1: pytest.approx((0.0, 0.0, 1.0))} and "private" not in note


def test_private_file_for_another_store_is_ignored(store, xdg):
    write_private(store, {**GOLDEN, "store": "/somewhere/else/cell_dsr.ome.zarr"})
    # opym's locate() skips a private file recorded for another store, so there is nothing to read and nothing to say
    assert alignment.read_alignment(store, *ARGS) == ({}, None)


def test_private_file_for_a_differently_shaped_store_is_ignored(store, xdg):
    write_private(store, {**GOLDEN, "store": os.path.realpath(store), "shape_zyx": [9, 20, 18]})
    off, note = alignment.read_alignment(store, *ARGS)
    assert off == {} and "ignored" in note


def test_no_private_file_is_still_no_note(store, xdg):
    assert alignment.read_alignment(store, *ARGS) == ({}, None)


# --- alignment never stops a store from opening ---


def test_an_opym_without_align_gives_a_note_and_opens_unaligned(store, monkeypatch):
    write(store, GOLDEN)
    monkeypatch.setitem(sys.modules, "opym.align.sidecar", None)  # `from opym.align import sidecar` -> ImportError
    monkeypatch.setitem(sys.modules, "opym.align", None)
    im = open_image(store)
    note = alignment.safe_apply_to_image(im, store)
    assert im.channel_offsets == {} and "skipped" in note and "ModuleNotFoundError" in note and "unaligned" in note
    assert im.level_origin(0, 1) == (0.0, 0.0, 0.0)


def test_any_alignment_failure_gives_a_note_and_opens_unaligned(store, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(sidecar, "locate", boom)
    im = open_image(store)
    note = alignment.safe_apply_to_image(im, store)
    assert im.channel_offsets == {} and "skipped" in note and "boom" in note


def test_safe_apply_matches_apply_when_all_is_well(store):
    write(store, GOLDEN)
    im = open_image(store)
    note = alignment.safe_apply_to_image(im, store)
    assert "mScarlet 561" in note and im.channel_offsets == {1: pytest.approx((-0.26, -0.15, 1.7))}
