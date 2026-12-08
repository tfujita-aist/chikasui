import pytest

from chikasui.gui.widgets.color_interval_table import (
    ColorIntervalTableError,
    parse_interval_clipboard,
)


def test_parse_tab_separated_intervals():
    text = "0\tblue\t0.01\tblue\n0.01\tblue\t0.1\t#00ffff\n"

    rows = parse_interval_clipboard(text)

    assert len(rows) == 2

    assert rows[0].minimum == pytest.approx(0.0)
    assert rows[0].minimum_color == ("#0000ff")
    assert rows[0].maximum == pytest.approx(0.01)
    assert rows[0].maximum_color == ("#0000ff")

    assert rows[1].minimum == pytest.approx(0.01)
    assert rows[1].maximum == pytest.approx(0.1)
    assert rows[1].maximum_color == ("#00ffff")


def test_parse_accepts_header_row():
    text = "Minimum\tMinimum color\tMaximum\tMaximum color\n0\tblue\t1\tred\n"

    rows = parse_interval_clipboard(text)

    assert len(rows) == 1
    assert rows[0].minimum == pytest.approx(0.0)
    assert rows[0].maximum == pytest.approx(1.0)


def test_parse_accepts_rgb_with_commas():
    text = "0\t0, 0, 255\t1\t255, 0, 0\n"

    rows = parse_interval_clipboard(text)

    assert rows[0].minimum_color == ("#0000ff")
    assert rows[0].maximum_color == ("#ff0000")


def test_parse_sorts_by_minimum():
    text = "1\tyellow\t10\tred\n0\tblue\t1\tcyan\n"

    rows = parse_interval_clipboard(text)

    assert rows[0].minimum == pytest.approx(0.0)
    assert rows[1].minimum == pytest.approx(1.0)


def test_parse_ignores_empty_rows():
    text = "\n0\tblue\t1\tred\n\n"

    rows = parse_interval_clipboard(text)

    assert len(rows) == 1


def test_parse_rejects_empty_clipboard():
    with pytest.raises(
        ColorIntervalTableError,
        match="Clipboard data is empty",
    ):
        parse_interval_clipboard("")


def test_parse_rejects_wrong_column_count():
    text = "0\tblue\t1\n"

    with pytest.raises(
        ColorIntervalTableError,
        match="expected 4",
    ):
        parse_interval_clipboard(text)


def test_parse_rejects_invalid_number():
    text = "not-a-number\tblue\t1\tred\n"

    with pytest.raises(
        ColorIntervalTableError,
        match="invalid Minimum",
    ):
        parse_interval_clipboard(text)


def test_parse_rejects_nonfinite_number():
    text = "nan\tblue\t1\tred\n"

    with pytest.raises(
        ColorIntervalTableError,
        match="must be finite",
    ):
        parse_interval_clipboard(text)


def test_parse_rejects_invalid_color():
    text = "0\tnot-a-color\t1\tred\n"

    with pytest.raises(
        ColorIntervalTableError,
        match="invalid Minimum color",
    ):
        parse_interval_clipboard(text)
