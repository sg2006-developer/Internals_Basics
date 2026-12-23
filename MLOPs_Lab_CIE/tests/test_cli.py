import json

import pytest

from src import predict_cli

ARGS = [
    "--slope_degrees",
    "31.9",
    "--rainfall_mm",
    "315.3",
    "--soil_depth_m",
    "2.4",
    "--vegetation_index",
    "0.6",
]


def test_cli_prints_prediction(isolated_dirs, capsys):
    assert predict_cli.main(ARGS) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["prediction"] == pytest.approx(54.6953, abs=1e-4)
    assert out["test_input"]["rainfall_mm"] == 315.3


def test_cli_rejects_out_of_range(isolated_dirs):
    with pytest.raises(SystemExit):
        predict_cli.main([*ARGS[:-1], "2.0"])


def test_cli_save_result(isolated_dirs):
    predict_cli.main([*ARGS, "--save-result"])
    assert (isolated_dirs["results"] / "step2_s3.json").exists()
