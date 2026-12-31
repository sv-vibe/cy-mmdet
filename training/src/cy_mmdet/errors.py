"""Errors that the user can correct."""


class InputError(ValueError):
    """The command line reports this without a traceback; other errors keep theirs."""
