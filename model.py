"""Public model factory for the stDiff, IMD-T and SpaDiT pipelines."""

if __package__:
    from .gene_attention.model import *  # noqa: F403
    from .gene_attention.model import __all__ as __all__
else:
    from gene_attention.model import *  # noqa: F403
    from gene_attention.model import __all__ as __all__
