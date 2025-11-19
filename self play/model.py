
import io
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import chess
import chess.pgn


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return F.relu(out)

class ChessModel(nn.Module):
    def __init__(self, output_dim, num_blocks=8):
        super().__init__()
        self.conv_in = nn.Conv2d(30, 128, kernel_size=3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(128)
        
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(128) for _ in range(num_blocks)]
        )

        self.policy1 = nn.Linear(128*8*8,512)
        self.policy3 = nn.Linear(512,256)
        self.policy2 = nn.Linear(256, output_dim)

        self.value1 = nn.Linear(128 * 8 * 8, 512)
        self.value3 = nn.Linear(512,256)
        self.value2 = nn.Linear(256, 1)

    def forward(self, x):
        x = F.relu(self.bn_in(self.conv_in(x)))
        x = self.res_blocks(x)

        
        x = x.view(x.size(0), -1)
        
        p = F.relu(self.policy1(x))
        p = F.relu(self.policy3(p))
        p = self.policy2(p)

        v = F.relu(self.value1(x))
        v = F.relu(self.value3(v))
        v = torch.tanh(self.value2(v))

        return p,v
