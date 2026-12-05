"""Angular Spectrum Method free-space propagation (differentiable, torch)."""
import torch
import math


def angular_spectrum_propagate(field, wavelength, z, pixel_size):
    """Propagate a complex field [..., N, N] by distance z (same length unit as wavelength).

    ASM: U_out = IFFT( FFT(U_in) * exp(i*2*pi*z*sqrt(1/lambda^2 - fx^2 - fy^2)) )
    Evanescent components are suppressed.

    Note: the discrete Fourier transform imposes periodic boundary conditions.
    Callers that need a finite aperture (release v2) zero-pad the field to a
    larger window before calling this function; see train_single_padded.py.
    """
    N = field.shape[-1]
    dev = field.device
    fx = torch.fft.fftfreq(N, d=pixel_size, device=dev, dtype=torch.float32)
    fy = torch.fft.fftfreq(N, d=pixel_size, device=dev, dtype=torch.float32)
    FX, FY = torch.meshgrid(fx, fy, indexing="ij")
    kz2 = (1.0 / wavelength) ** 2.0 - FX ** 2.0 - FY ** 2.0
    # propagating only (evanescent -> 0 transmission)
    H = torch.exp(1j * 2.0 * math.pi * z * torch.sqrt(torch.clamp(kz2, min=0.0)))
    H = H.to(dtype=field.dtype)
    F = torch.fft.fft2(field)
    out = torch.fft.ifft2(F * H)
    return out
