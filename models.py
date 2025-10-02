import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

from blocks import ConvBlock, ResBlock


class Generator(nn.Module):
    def __init__(self, img_channels, num_features=64, num_residuals=9):
        super().__init__()

        self.initial = nn.Sequential(
            nn.Conv2d(img_channels, num_features, kernel_size=7, stride=1, padding=3, padding_mode="reflect"),
            nn.ReLU(inplace=True)
        )

        self.down_blocks = nn.ModuleList([
            ConvBlock(num_features, num_features * 2, kernel_size=3, stride=2, padding=1),
            ConvBlock(num_features * 2, num_features * 4, kernel_size=3, stride=2, padding=1)
        ])

        self.residual_block = nn.Sequential(
            *[ResBlock(num_features * 4) for _ in range(num_residuals)]
        )

        self.up_blocks = nn.ModuleList([
            ConvBlock(num_features * 4, num_features * 2, down=False, kernel_size=3, stride=2, padding=1,
                      output_padding=1),
            ConvBlock(num_features * 2, num_features * 1, down=False, kernel_size=3, stride=2, padding=1,
                      output_padding=1)
        ])

        self.output_layer = nn.Conv2d(num_features, img_channels, kernel_size=7, stride=1, padding=3,
                                      padding_mode="reflect")

    def forward(self, x):
        out = self.initial(x)

        for block in self.down_blocks:
            out = block(out)

        out = self.residual_block(out)

        for block in self.up_blocks:
            out = block(out)

        out = self.output_layer(out)

        return torch.tanh(out)

    def predict(self, x):
        self.eval()
        if len(x.shape) == 3:
            x = x.unsqueeze(0)

        with torch.no_grad():
            out = self.forward(x)

        res = out.squeeze(0).permute(1, 2, 0).cpu().numpy()
        res = (res + 1) / 2
        res = (res * 255).astype(np.uint8)

        return res

generator_monet = Generator(3)
generator_real = Generator(3)

device = "mps" if torch.backends.mps.is_available() else "cpu"


try:
    generator_monet.load_state_dict(torch.load('weights/generator_to_monet.pt', map_location=device))
    generator_real.load_state_dict(torch.load('weights/generator_to_real.pt', map_location=device))

    print("All keys matched successfully!")
except Exception as e:
    print(f"Error: {e}")
    raise e

