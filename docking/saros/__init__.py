"""Saros. Repeated box-only searches with compact scoring on one CPU thread."""


def require(condition, message):
    if not condition:
        raise ValueError(message)
