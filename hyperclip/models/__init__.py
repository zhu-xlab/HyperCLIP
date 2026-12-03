from .encoder import SpectralTransformerEncoder
from .clip import SpectralCLIP


def build_hyperclip():
    """Build HyperCLIP with the architecture used in the paper."""
    return SpectralCLIP(SpectralTransformerEncoder())


__all__ = ["SpectralTransformerEncoder", "SpectralCLIP", "build_hyperclip"]
