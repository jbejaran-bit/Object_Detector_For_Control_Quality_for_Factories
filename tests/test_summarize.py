import math

import pandas as pd
import pytest

import summarize_seeded_bits8_markdown as summarize


def _frame():
    return pd.DataFrame(
        {
            "category": ["bottle"] * 5 + ["cable"] * 5,
            "image_auroc": [0.8, 0.82, 0.79, 0.81, 0.8,
                            0.7, 0.72, 0.71, 0.69, 0.7],
            "pixel_auroc": [0.9] * 10,
        }
    )


def test_build_markdown_table_mean_and_sd():
    table = summarize.build_markdown_table(_frame())
    assert "| bottle | 0.8040 ± 0.0114 | 0.9000 ± 0.0000 |" in table
    assert "| cable | 0.7040 ± 0.0114 | 0.9000 ± 0.0000 |" in table


def test_format_mean_sd_nan_sd_becomes_zero():
    assert summarize.format_mean_sd(0.8, math.nan) == "0.8000 ± 0.0000"


def test_load_csv_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("category,image_auroc\nbottle,0.8\n")
    with pytest.raises(ValueError, match="pixel_auroc"):
        summarize.load_csv(str(path))


def test_load_csv_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        summarize.load_csv(str(tmp_path / "nope.csv"))
