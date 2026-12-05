"""pipecheck: quiet-error checks for sensor pipelines.

Three checks, one module each:

- ``polarity``: is the signal upright or flipped?
- ``clock``: does the sample clock run at the spec rate?
- ``repeat``: is a feature repeatable enough to train on?
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
