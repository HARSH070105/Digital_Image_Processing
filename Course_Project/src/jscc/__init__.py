"""Joint Source-and-Channel Coding (JSCC) with Unequal Error Protection (UEP) for arbitrary spectra."""

from .channel import ChannelProfile, HeterogeneousOFDMChannel, water_filling_power
from .fec import LDPCManager, RCPCManager
from .io_utils import ImageCube, discover_all_datasets, discover_images, load_grayscale_image, load_image_cube
from .metrics import compute_ergas, compute_image_metrics, compute_sam_degrees
from .pipeline import EndToEndResult, JSCCTransceiver
from .rd_optimizer import AllocationSolution, DiscreteLagrangianOptimizer
from .spectral import SpectralTransformState, forward_spectral_transform, inverse_spectral_transform
from .spiht import PacketizedSPIHTCodec, SPIHTCodec
from .wavelets import WaveletPyramid, decompose_dwt, reconstruct_dwt

__all__ = [
    "AllocationSolution",
    "ChannelProfile",
    "DiscreteLagrangianOptimizer",
    "EndToEndResult",
    "HeterogeneousOFDMChannel",
    "ImageCube",
    "JSCCTransceiver",
    "LDPCManager",
    "PacketizedSPIHTCodec",
    "RCPCManager",
    "SPIHTCodec",
    "SpectralTransformState",
    "WaveletPyramid",
    "compute_ergas",
    "compute_image_metrics",
    "compute_sam_degrees",
    "decompose_dwt",
    "discover_all_datasets",
    "discover_images",
    "forward_spectral_transform",
    "inverse_spectral_transform",
    "load_grayscale_image",
    "load_image_cube",
    "reconstruct_dwt",
    "water_filling_power",
]
