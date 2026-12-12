# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Register optional residual quantization with vLLM."""

from residual_quantization.plugin import register_residual_quantization as register

__all__ = ("register",)
