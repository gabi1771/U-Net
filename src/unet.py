import torch
import torch.nn as nn

class DoubleConv(nn.Module):
  def __init__(self, in_channels, out_channels):
    super().__init__()
    self.conv_op = nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(inplace=True)
    )

  def forward(self, x):
    return self.conv_op(x)

class DownSample(nn.Module):
  def __init__(self, in_channels, out_channels):
    super().__init__()
    self.conv = DoubleConv(in_channels, out_channels)
    self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

  def forward(self,x):
    conv_x = self.conv(x)
    pool_x = self.pool(conv_x)
    return conv_x, pool_x


class UpSample(nn.Module):
  def __init__(self, in_channels, out_channels):
    super().__init__()
    self.upsample = nn.ConvTranspose2d(in_channels, in_channels//2, kernel_size=2, stride=2)
    self.conv = self.conv = DoubleConv(in_channels, out_channels)

  def forward(self, x_encoder, x_decoder):
    x_decoder = self.upsample(x_decoder)
    x = torch.cat([x_encoder, x_decoder], 1)
    return self.conv(x)
  

class UNet(nn.Module):
  def __init__(self, in_channels, nb_classes):
      super().__init__()
      self.encoder_layer_1 = DownSample(in_channels, 64)
      self.encoder_layer_2 = DownSample(64, 128)
      self.encoder_layer_3 = DownSample(128, 256)
      self.encoder_layer_4 = DownSample(256, 512)

      self.bottleneck_layer = DoubleConv(512, 1024)

      self.decoder_layer_1 = UpSample(1024, 512)
      self.decoder_layer_2 = UpSample(512, 256)
      self.decoder_layer_3 = UpSample(256, 128)
      self.decoder_layer_4 = UpSample(128, 64)

      self.output_layer = nn.Conv2d(64, nb_classes, kernel_size=1)

  def forward(self, x):
      e1, p1 = self.encoder_layer_1(x)
      e2, p2 = self.encoder_layer_2(p1)
      e3, p3 = self.encoder_layer_3(p2)
      e4, p4 = self.encoder_layer_4(p3)

      b = self.bottleneck_layer(p4)

      d1 = self.decoder_layer_1(e4,b)
      d2 = self.decoder_layer_2(e3,d1)
      d3 = self.decoder_layer_3(e2,d2)
      d4 = self.decoder_layer_4(e1,d3)

      out = self.output_layer(d4)

      return out