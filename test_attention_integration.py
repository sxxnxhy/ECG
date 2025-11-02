"""Quick unit test to verify TCNAttention integrates with baselines (shape checks).

Run: python code/ECG/test_attention_integration.py
"""
import torch
from baseline_models import ResNet1D, EfficientNet1D, LSTMClassifier, CNNLSTM, TransformerEncoder1D


def run_check(model, name):
    model.eval()
    x = torch.randn(2, 1, 500)
    with torch.no_grad():
        out = model(x)
    print(f"{name}: output shape = {tuple(out.shape)}")


def main():
    num_classes = 5
    models = {
        'ResNet1D': ResNet1D(in_channels=1, num_classes=num_classes, use_tcn_attn=True),
        'EfficientNet1D': EfficientNet1D(in_channels=1, num_classes=num_classes, use_tcn_attn=True),
        'LSTM': LSTMClassifier(in_channels=1, num_classes=num_classes, use_tcn_attn=True),
        'CNN-LSTM': CNNLSTM(in_channels=1, num_classes=num_classes, use_tcn_attn=True),
        'Transformer1D': TransformerEncoder1D(in_channels=1, num_classes=num_classes, use_tcn_attn=True)
    }

    for name, m in models.items():
        run_check(m, name)


if __name__ == '__main__':
    main()
