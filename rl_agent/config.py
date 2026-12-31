from dataclasses import dataclass

@dataclass
class RLConfig():
    in_channels: int = 3
    w: int = 320
    h: int = 240
    emb_dim: int = 256
    act_dim: int = 4
    dropout: int = 0.1