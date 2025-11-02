import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=7, stride=1, padding=None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class CNN1D(nn.Module):
    """Simple 1D CNN baseline"""
    def __init__(self, in_channels=1, num_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(in_channels, 32, kernel_size=7),
            nn.MaxPool1d(2),
            ConvBlock(32, 64, kernel_size=5),
            nn.MaxPool1d(2),
            ConvBlock(64, 128, kernel_size=3),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + x)


class ResNet1D(nn.Module):
    """Lightweight ResNet-like 1D model"""
    def __init__(self, in_channels=1, num_classes=5, base_channels=32, num_blocks=3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=7, padding=3),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        blocks = []
        for _ in range(num_blocks):
            blocks.append(ResidualBlock(base_channels))
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(base_channels, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.head(x)
        return x


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.depthwise = nn.Conv1d(in_ch, in_ch, kernel_size, stride=stride, padding=padding, groups=in_ch)
        self.pointwise = nn.Conv1d(in_ch, out_ch, 1)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class MobileNet1D(nn.Module):
    """A tiny MobileNet-like 1D model using depthwise separable convs"""
    def __init__(self, in_channels=1, num_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock(in_channels, 32, kernel_size=3),
            DepthwiseSeparableConv(32, 64, kernel_size=3),
            nn.MaxPool1d(2),
            DepthwiseSeparableConv(64, 128, kernel_size=3),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


class LSTMClassifier(nn.Module):
    def __init__(self, in_channels=1, hidden_size=128, num_layers=2, num_classes=5, bidirectional=False):
        super().__init__()
        self.rnn = nn.LSTM(input_size=in_channels, hidden_size=hidden_size,
                           num_layers=num_layers, batch_first=True,
                           bidirectional=bidirectional)
        factor = 2 if bidirectional else 1
        self.fc = nn.Linear(hidden_size * factor, num_classes)

    def forward(self, x):
        # x: (B, C, L) -> (B, L, C)
        x = x.permute(0, 2, 1)
        out, _ = self.rnn(x)
        out = out[:, -1, :]
        return self.fc(out)


class RNNClassifier(nn.Module):
    def __init__(self, in_channels=1, hidden_size=128, num_layers=1, num_classes=5):
        super().__init__()
        self.rnn = nn.RNN(input_size=in_channels, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        out, _ = self.rnn(x)
        out = out[:, -1, :]
        return self.fc(out)


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc1 = nn.Conv1d(channels, channels // reduction, 1)
        self.fc2 = nn.Conv1d(channels // reduction, channels, 1)

    def forward(self, x):
        # x: (B, C, L)
        s = x.mean(-1, keepdim=True)
        s = F.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s


class MBConv1D(nn.Module):
    """Simplified MBConv (inverted residual) for 1D signals"""
    def __init__(self, in_ch, out_ch, expansion=4, kernel_size=3, stride=1):
        super().__init__()
        mid = in_ch * expansion
        padding = kernel_size // 2
        self.use_res = (in_ch == out_ch) and (stride == 1)
        self.expand = nn.Conv1d(in_ch, mid, 1)
        self.bn0 = nn.BatchNorm1d(mid)
        self.dw = nn.Conv1d(mid, mid, kernel_size, stride=stride, padding=padding, groups=mid)
        self.bn1 = nn.BatchNorm1d(mid)
        self.se = SEBlock(mid)
        self.project = nn.Conv1d(mid, out_ch, 1)
        self.bn2 = nn.BatchNorm1d(out_ch)

    def forward(self, x):
        out = F.relu(self.bn0(self.expand(x)))
        out = F.relu(self.bn1(self.dw(out)))
        out = self.se(out)
        out = self.bn2(self.project(out))
        if self.use_res:
            return out + x
        return out


class EfficientNet1D(nn.Module):
    """Tiny EfficientNet-like model for 1D signals"""
    def __init__(self, in_channels=1, num_classes=5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU()
        )
        self.mb1 = MBConv1D(16, 24, expansion=4, stride=2)
        self.mb2 = MBConv1D(24, 40, expansion=4, stride=2)
        self.mb3 = MBConv1D(40, 80, expansion=4, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(80, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.mb1(x)
        x = self.mb2(x)
        x = self.mb3(x)
        x = self.head(x)
        return x


class CNNLSTM(nn.Module):
    """Convolutional feature extractor followed by LSTM"""
    def __init__(self, in_channels=1, conv_channels=64, lstm_hidden=128, num_classes=5):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBlock(in_channels, conv_channels, kernel_size=7),
            nn.MaxPool1d(2),
            ConvBlock(conv_channels, conv_channels, kernel_size=5),
            nn.MaxPool1d(2)
        )
        self.lstm = nn.LSTM(input_size=conv_channels, hidden_size=lstm_hidden, batch_first=True)
        self.fc = nn.Linear(lstm_hidden, num_classes)

    def forward(self, x):
        # x: (B, C, L) -> conv -> (B, C', L') -> (B, L', C') for LSTM
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)


class PositionalEncoding1D(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape (B, L, D)
        L = x.size(1)
        return x + self.pe[:, :L, :]


class TransformerEncoder1D(nn.Module):
    """Transformer encoder-based classifier for 1D signals"""
    def __init__(self, in_channels=1, d_model=64, n_heads=4, num_layers=2, num_classes=5):
        super().__init__()
        self.proj = nn.Conv1d(in_channels, d_model, 1)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=128)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos = PositionalEncoding1D(d_model)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):
        # x: (B, C, L) -> (B, L, D)
        x = self.proj(x).permute(0, 2, 1)
        x = self.pos(x)
        x = self.encoder(x)  # (B, L, D)
        out = x.mean(1)
        return self.fc(out)
