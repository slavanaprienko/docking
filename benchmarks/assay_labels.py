"""Interpret the measured assay label shared by the benchmark commands."""


def get_label(row):
    label = row["active"]
    if label not in (True, False, 0, 1):
        raise ValueError("Expected binary active indicator")
    return int(label)
