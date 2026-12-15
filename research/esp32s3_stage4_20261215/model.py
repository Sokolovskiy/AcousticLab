"""Full canonical YAMNet classifier transferred exactly from Keras weights."""
import numpy as np
import torch
from torch import nn
from common import HERE, read


class YAMNet(nn.Module):
    def __init__(self):
        super().__init__()
        weights = np.load(HERE / 'prepared/weights.npz')
        layers = read(HERE / 'keras-layers.json')
        modules = []
        channels, height, width = 1, 96, 64
        for layer in layers:
            values = [weights[key] for key in layer['keys']]
            kind = layer['type']
            if kind in {'Conv2D', 'DepthwiseConv2D'}:
                kernel = values[0]
                size = kernel.shape[0]
                number = int(layer['name'].split('/')[0].replace('layer', ''))
                stride = 2 if number in {1, 3, 5, 7, 13} and 'pointwise' not in layer['name'] else 1
                pad_h = max(0, (int(np.ceil(height / stride)) - 1) * stride + size - height)
                pad_w = max(0, (int(np.ceil(width / stride)) - 1) * stride + size - width)
                modules.append(nn.ZeroPad2d((pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)))
                depthwise = kind == 'DepthwiseConv2D'
                out = channels if depthwise else kernel.shape[3]
                conv = nn.Conv2d(channels, out, size, stride, bias=False, groups=channels if depthwise else 1)
                value = kernel.transpose(2, 3, 0, 1) if depthwise else kernel.transpose(3, 2, 0, 1)
                conv.weight.data.copy_(torch.from_numpy(value.copy()))
                modules.append(conv)
                channels, height, width = out, int(np.ceil(height / stride)), int(np.ceil(width / stride))
            elif kind == 'BatchNormalization':
                beta, mean, variance = values
                bn = nn.BatchNorm2d(channels, eps=1e-4)
                bn.weight.data.fill_(1)
                bn.bias.data.copy_(torch.from_numpy(beta))
                bn.running_mean.copy_(torch.from_numpy(mean))
                bn.running_var.copy_(torch.from_numpy(variance))
                modules.extend([bn, nn.ReLU()])
            elif kind == 'Dense':
                self.fc = nn.Linear(1024, 521)
                self.fc.weight.data.copy_(torch.from_numpy(values[0].T.copy()))
                self.fc.bias.data.copy_(torch.from_numpy(values[1]))
            else:
                raise ValueError(kind)
        self.backbone = nn.Sequential(*modules)

    def forward(self, x):
        return torch.sigmoid(self.fc(self.backbone(x).mean((2, 3))))
