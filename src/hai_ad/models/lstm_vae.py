"""Sequence-to-sequence LSTM-VAE and deterministic LSTM-AE (ablation)."""

from __future__ import annotations

import torch
from torch import nn


class SequenceLSTMVAE(nn.Module):
    """Encoder-Decoder LSTM for multivariate time-series reconstruction.

    When variational=False, behaves as a deterministic LSTM-AE (beta=0).
    """

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int = 128,
        latent_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.1,
        variational: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.variational = variational

        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.to_mu = nn.Linear(hidden_dim, latent_dim)
        self.to_logvar = nn.Linear(hidden_dim, latent_dim) if variational else None

        self.latent_to_dec = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, (h_n, _) = self.encoder(x)
        h_last = h_n[-1]  # (B, H)
        mu = self.to_mu(h_last)
        if not self.variational or self.to_logvar is None:
            return mu, None
        # Clamp log-variance for numerical stability in exp()
        logvar = torch.clamp(self.to_logvar(h_last), min=-10.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor | None) -> torch.Tensor:
        if logvar is None or not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, seq_len: int) -> torch.Tensor:
        dec_in = torch.tanh(self.latent_to_dec(z)).unsqueeze(1).repeat(1, seq_len, 1)
        dec_out, _ = self.decoder(dec_in)
        return self.output_proj(dec_out)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        seq_len = x.shape[1]
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z, seq_len)
        return x_hat, mu, logvar


def compute_elbo_components(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (reconstruction_mse, kl_mean_per_latent_dim)."""
    recon_loss = torch.mean((x - x_hat) ** 2)
    if logvar is None:
        return recon_loss, torch.zeros((), device=x.device, dtype=x.dtype)
    kl_per_sample = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    return recon_loss, torch.mean(kl_per_sample)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_optimizer_param_groups(
    model: nn.Module,
    weight_decay: float,
) -> list[dict]:
    """Split parameters so biases (including LSTM bias_ih_l*/bias_hh_l*) skip L2 decay."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if "bias" in lname or "norm" in lname:
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]