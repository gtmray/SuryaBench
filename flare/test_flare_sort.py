"""Reproduce SuryaBench's flare-class sorting with synthetic events."""

from tempfile import TemporaryDirectory
import pandas as pd
from flare_index_creator import (
    rolling_window,
    sub_class_num,
    goes_class_to_flux,
)


def test_numeric_sort_and_threshold():
    events = pd.DataFrame(
        {
            "event_starttime": ["2024-01-01 01:00:00", "2024-01-01 02:00:00"],
            "fl_goescls": ["X2.0", "X10.0"],
        }
    )
    tmp = TemporaryDirectory()
    result = rolling_window(
        events.copy(),
        False,
        tmp.name + "/",
        "2024-01-01",
        "2024-01-01 01:00:00",
        {"hours": 1},
        {"hours": 23, "minutes": 59, "seconds": 59},
        "X10.0",
        10,
    )
    reported = result.iloc[0]["max_goes_class"]
    physical = events.iloc[sub_class_num(events).argmax()]["fl_goescls"]
    print("Synthetic events:", events["fl_goescls"].tolist())
    print("SuryaBench maximum:", reported, "| numeric maximum:", physical)
    print("SuryaBench label_max:", result.iloc[0]["label_max"])
    assert reported == physical == "X10.0"
    assert result.iloc[0]["label_max"] == 1
    below = rolling_window(
        events.iloc[[0]].copy(),
        False,
        tmp.name + "/",
        "2024-01-01",
        "2024-01-01 01:00:00",
        {"hours": 1},
        {"hours": 23, "minutes": 59, "seconds": 59},
        "X10.0",
        10,
    )
    assert below.iloc[0]["max_goes_class"] == "X2.0"
    assert below.iloc[0]["label_max"] == 0
    tmp.cleanup()


def test_goes_flux_order():
    flux = goes_class_to_flux(
        pd.Series(["A1.0", "B1.0", "C1.0", "M1.0", "X1.0", "X2.0", "X10.0"])
    )
    assert flux.is_monotonic_increasing
    assert abs(flux.iloc[-1] - 1e-3) < 1e-12
