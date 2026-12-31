import torch
import torch.nn as nn

class RLAgentMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.act_func = nn.ELU()
        self.dropout = nn.Dropout(config.dropout)
        self.flatten = nn.Flatten()

        self.emb_proj = nn.Linear(config.h * config.w * config.in_channels, config.emb_dim)
        self.act_proj =  nn.Linear(config.emb_dim, config.act_dim)

    def forward(self, x):
        x = self.flatten(x)
        x = self.act_func(self.emb_proj(x))
        x = self.act_proj(self.dropout(x))
        return x


class RLAgentConv(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.act_func = nn.ELU()
        self.max_pool = nn.MaxPool2d(3, stride=1, padding=1)
        self.dropout = nn.Dropout(config.dropout)

        self.conv_1 = nn.Conv2d(config.in_channels, 8, 3, stride=2, padding=1) # 120 X 160 X 8
        self.conv_2 = nn.Conv2d(8, 16, 3, stride=2, padding=1) # 60 X 80 X 16
        self.conv_3 = nn.Conv2d(16, 16, 3, stride=2, padding=1) # 30 X 40 X 16
        self.conv_4 = nn.Conv2d(16, 32, 3, stride=2, padding=1) # 15 X 20 X 32
        self.flatten = nn.Flatten()
        self.emb_proj = nn.Linear(15 * 20 * 32, config.emb_dim)
        self.act_proj =  nn.Linear(config.emb_dim, config.act_dim)

        """
        Expected dimentionality:
        torch.Size([B, 3, 240, 320])
        torch.Size([B, 8, 120, 160])
        torch.Size([B, 16, 60, 80])
        torch.Size([B, 16, 30, 40])
        torch.Size([B, 32, 15, 20])
        torch.Size([B, 9600])
        torch.Size([B, 256])
        torch.Size([B, 4])
        """

    def forward(self, x):
        x = self.max_pool(self.act_func(self.conv_1(x)))
        x = self.max_pool(self.act_func(self.conv_2(x)))
        x = self.max_pool(self.act_func(self.conv_3(x)))
        x = self.max_pool(self.act_func(self.conv_4(x)))
        x = self.flatten(x)
        x = self.act_func(self.emb_proj(x))
        x = self.act_proj(self.dropout(x))
        return x