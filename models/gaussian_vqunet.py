from math import ceil
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.blocks import DownBlock, MidBlock, UpBlock

class GaussianISOFilter(nn.Module):
    """
    Fully differentiable approximation of ISO 16610-21 Gaussian filter.
        - Fixed kernel size (large support), Gaussian shape controlled continuously by cutoff.
        - No truncation based on cutoff -> avoids discrete changes in kernel size.
        - Cutoff is learned smoothly via backpropagation.
        - Numerically stable and suitable for deep learning.

    Approximation:
        - Does not strictly enforce ISO truncation (Lc = 0.5), 
            but converges to the same behavior if kernel_size is sufficiently large.

    Use when:
        - training neural networks (end-to-end)
        - learning cutoff or integrating physical filtering into models
    """
    
    def __init__(self, dx=1000/480, dy=5000/480, init_cutoff=90, k_factor=4):
        super().__init__()

        self.dx = dx
        self.dy = dy

        # Initial cutoff at X in physical units (mm)
        cutoff_x_mm = init_cutoff * dx
        self.log_cutoff_x = nn.Parameter(torch.log(torch.tensor(cutoff_x_mm, dtype=torch.float32)))

        # Initial cutoff at Y: same physical size as X (isotropic)
        cutoff_y_mm = cutoff_x_mm
        self.log_cutoff_y = nn.Parameter(torch.log(torch.tensor(cutoff_y_mm, dtype=torch.float32)))

        # Fixed large kernel size (sufficient support)
        self.kernel_size_x = 2 * ceil(k_factor * cutoff_x_mm / dx) + 1
        self.kernel_size_y = 2 * ceil(k_factor * cutoff_y_mm / dy) + 1

        # Centered grids for separable convolutions
        grid_x = torch.arange(-(self.kernel_size_x // 2), self.kernel_size_x // 2 + 1)
        grid_y = torch.arange(-(self.kernel_size_y // 2), self.kernel_size_y // 2 + 1)
        self.register_buffer("grid_x", grid_x.view(1, 1, 1, -1).float())
        self.register_buffer("grid_y", grid_y.view(1, 1, -1, 1).float())

    def forward(self, x):
        B, C, H, W = x.shape

        # Stored cutoffs in mm
        cutoff_x = torch.exp(self.log_cutoff_x)
        cutoff_y = torch.exp(self.log_cutoff_y)

        # Number of discrete intervals
        nicut_x = cutoff_x / self.dx
        nicut_y = cutoff_y / self.dy

        # ISO scale for the Gaussian distribution
        alc_x = 0.469718639349826 * nicut_x
        alc_y = 0.469718639349826 * nicut_y

        # Separable Gaussian weights
        w_x = torch.exp(-torch.pi * (self.grid_x / alc_x) ** 2) / alc_x
        w_y = torch.exp(-torch.pi * (self.grid_y / alc_y) ** 2) / alc_y

        # Normalization
        w_x = w_x / w_x.sum()
        w_y = w_y / w_y.sum()

        # Depthwise conv
        w_x = w_x.repeat(C, 1, 1, 1)
        w_y = w_y.repeat(C, 1, 1, 1)

        # Convolution in X
        pad_x = w_x.shape[-1] // 2
        x = F.pad(x, (pad_x, pad_x, 0, 0), mode="replicate")
        x = F.conv2d(x, w_x, groups=C)

        # Convolution in Y
        pad_y = w_y.shape[-2] // 2
        x = F.pad(x, (0, 0, pad_y, pad_y), mode="replicate")
        x = F.conv2d(x, w_y, groups=C)

        return x

class GaussianVqUnet(nn.Module):
    def __init__(self, in_channels=1, dx=1000/480, dy=5000/480):
        super().__init__()
        self.model_name = "GaussianVqUnet"

        # ================= ENCODER =================
        self.encoder_conv_in = nn.Conv2d(
            in_channels=in_channels,
            out_channels=32,
            kernel_size=3,
            stride=2,
            padding=1
        )

        self.down_block1 = DownBlock(
            32, 64, t_emb_dim=None, down_sample=True,
            num_heads=16, num_layers=1, attn=False, norm_channels=32
        )

        self.down_block2 = DownBlock(
            64, 128, t_emb_dim=None, down_sample=True,
            num_heads=16, num_layers=1, attn=False, norm_channels=32
        )

        self.mid_block1 = MidBlock(
            128, 128, t_emb_dim=None,
            num_heads=16, num_layers=1, norm_channels=32
        )

        self.encoder_norm_out = nn.GroupNorm(32, 128)
        self.encoder_conv_out = nn.Conv2d(128, 3, kernel_size=3, padding=1)
        self.pre_quant_conv = nn.Conv2d(3, 3, kernel_size=1)
        self.embedding = nn.Embedding(256, 3)

        # ================= DECODER =================
        self.post_quant_conv = nn.Conv2d(3, 3, kernel_size=1)
        self.decoder_conv_in = nn.Conv2d(3, 128, kernel_size=3, padding=1)

        self.decoder_mid1 = MidBlock(
            128, 128, t_emb_dim=None,
            num_heads=16, num_layers=1, norm_channels=32
        )

        self.up_block1 = UpBlock(
            128, 64, t_emb_dim=None,
            up_sample=True, num_heads=16,
            num_layers=1, attn=False, norm_channels=32
        )

        self.up_block2 = UpBlock(
            64, 32, t_emb_dim=None,
            up_sample=True, num_heads=16,
            num_layers=1, attn=False, norm_channels=32
        )

        self.fuse1 = nn.Conv2d(128 + 64, 128, kernel_size=1)
        self.fuse2 = nn.Conv2d(64 + 32, 64, kernel_size=1)

        self.decoder_norm_out = nn.GroupNorm(32, 32)
        self.decoder_conv_out = nn.Conv2d(32, 1, kernel_size=3, padding=1)

        self.final_deconv = nn.ConvTranspose2d(
            1, 1,
            kernel_size=4, stride=2, padding=1
        )

        # ================= GAUSSIAN FILTER =================
        self.gaussian = GaussianISOFilter(dx=dx, dy=dy, init_cutoff=90.0)

    # ================= QUANTIZACIÓN =================
    def quantize(self, x):
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B, -1, C)
        dist = torch.cdist(x, self.embedding.weight[None, :].repeat(B, 1, 1))
        indices = torch.argmin(dist, dim=-1)

        quant = torch.index_select(self.embedding.weight, 0, indices.view(-1))
        x_flat = x.reshape(-1, C)

        commitment_loss = torch.mean((quant.detach() - x_flat) ** 2)
        codebook_loss = torch.mean((quant - x_flat.detach()) ** 2)

        quant = x_flat + (quant - x_flat).detach()
        quant = quant.reshape(B, H, W, C).permute(0, 3, 1, 2)

        losses = {
            "codebook_loss": codebook_loss,
            "commitment_loss": commitment_loss
        }

        return quant, losses

    # ================= ENCODE =================
    def encode(self, x):
        skip0 = self.encoder_conv_in(x)
        skip1 = self.down_block1(skip0)
        skip2 = self.down_block2(skip1)

        out = self.mid_block1(skip2)
        out = self.encoder_norm_out(out)
        out = F.silu(out)

        out = self.encoder_conv_out(out)
        out = self.pre_quant_conv(out)
        out, quant_losses = self.quantize(out)

        return out, quant_losses, (skip0, skip1)

    # ================= DECODE =================
    def decode(self, z, skips):
        skip0, skip1 = skips

        out = self.post_quant_conv(z)
        out = self.decoder_conv_in(out)
        out = self.decoder_mid1(out)

        out = self.up_block1(out)
        if out.shape[2:] != skip1.shape[2:]:
            out = F.interpolate(out, size=skip1.shape[2:], mode='bilinear', align_corners=False)
        if out.shape[1] == skip1.shape[1]:
            out = out + skip1

        out = self.up_block2(out)
        if out.shape[2:] != skip0.shape[2:]:
            out = F.interpolate(out, size=skip0.shape[2:], mode='bilinear', align_corners=False)
        if out.shape[1] == skip0.shape[1]:
            out = out + skip0

        out = self.decoder_norm_out(out)
        out = F.silu(out)
        out = self.decoder_conv_out(out)
        out = self.final_deconv(out)

        return out

    # ================= FORWARD =================
    def forward(self, x):
        z, quant_losses, skips = self.encode(x)
        out = self.decode(z, skips)
        
        # Apply a learnable Gaussian filter
        out = self.gaussian(out)
        return out, z, quant_losses