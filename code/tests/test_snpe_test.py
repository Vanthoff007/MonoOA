"""Tests for the SNPE test-set tool (no SDK, no weights)."""
import numpy as np
import pytest

from realtime.snpe_test import main, read_raw, to_layout


def test_nhwc_layout_moves_channels_last():
    x = np.arange(24, dtype=np.float32).reshape(1, 3, 2, 4)
    y = to_layout(x, "nhwc")
    assert y.shape == (1, 2, 4, 3)
    assert y[0, 1, 2, 0] == x[0, 0, 1, 2]
    assert to_layout(x, "nchw") is x


def test_wrong_size_output_is_rejected(tmp_path):
    np.zeros(5, np.float32).tofile(tmp_path / "a.raw")
    with pytest.raises(ValueError, match="5 values"):
        read_raw(tmp_path / "a.raw", (2, 3))


def _results(tmp_path, depth):
    want = np.full((1, 1, 2, 2), 10.0, np.float32)
    np.savez(tmp_path / "expected.npz", vda1=want, frame_hw=np.array([480, 640]))
    d = tmp_path / "results" / "vda1_gpu_float16" / "Result_0"
    d.mkdir(parents=True)
    np.full((1, 2, 2), depth, np.float32).tofile(d / "depth.raw")
    return ["--out", str(tmp_path), "check", "--results", str(tmp_path / "results")]


def test_check_reports_depth_error(tmp_path, capsys):
    assert main(_results(tmp_path, 11.0)) == 0
    assert "mean 0.10000" in capsys.readouterr().out


def test_check_rejects_nan(tmp_path):
    with pytest.raises(ValueError, match="NaN"):
        main(_results(tmp_path, np.nan))
