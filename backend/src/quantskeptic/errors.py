"""Exceptions.

The error types encode the tool's honesty rules: bad or missing data and
unrealistic cost settings are *refused loudly*, never papered over.
"""


class QuantSkepticError(Exception):
    """Base class for all quantskeptic errors."""


class DataIntegrityError(QuantSkepticError):
    """OHLCV data failed validation (schema, ordering, NaNs, OHLC relations)."""


class MissingDataError(QuantSkepticError):
    """Requested data could not be obtained. We never guess or fill in."""


class UnadjustedDataError(QuantSkepticError):
    """Stock data is not split/dividend-adjusted and no explicit override was given."""


class UnrealisticCostsError(QuantSkepticError):
    """Zero/negative trading costs requested without the explicit unrealistic flag."""


class LeakageError(QuantSkepticError):
    """An indicator or strategy used future information (look-ahead leakage)."""
