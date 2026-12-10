"""Internal feature-engineering building blocks.

The encoders in this package are implementation details of the algorithms that
use them. They are intentionally not exported: they are not part of the public
API, the algorithm specifications, or the preprocessing catalog. Import them
from their private modules inside algorithm implementations only.
"""

from .standard_scaler import StandardScaler

__all__ = ["StandardScaler"]
