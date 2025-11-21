# Model tanımları: CNN mimarisi ve yardımcı bloklar
import torch
import torch.nn as nn
import torch.nn.functional as F

# SE Block: Squeeze-and-Excitation mekanizması
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        reduced = max(1, channels // reduction)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

# Residual Block: Artık bağlantılı blok yapısı
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.se = SEBlock(out_channels)

        # Shortcut katmanı: boyut uyumsuzluğunda hizalamayı sağlar
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)

        out += identity
        out = F.relu(out)
        return out

# Conv Block: Residual veya normal konvolüsyon bloğu
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_residual=True):
        super(ConvBlock, self).__init__()
        self.use_residual = use_residual

        if use_residual:
            self.res_block = ResidualBlock(in_channels, out_channels, stride=2)
        else:
            self.conv1 = nn.Conv2d(in_channels, out_channels,
                                   kernel_size=3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.conv2 = nn.Conv2d(out_channels, out_channels,
                                   kernel_size=3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_channels)
            self.se = SEBlock(out_channels)
            self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        if self.use_residual:
            return self.res_block(x)
        else:
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.relu(self.bn2(self.conv2(x)))
            x = self.se(x)
            x = self.pool(x)
            return x

# Ana model: Duygu tanıma CNN modeli
class EmotionCNN(nn.Module):
    def __init__(self, num_classes=6):
        super(EmotionCNN, self).__init__()

        # Giriş katmanı: ilk konvolüsyon ve pooling
        self.initial_conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        # Derin özellik çıkarımı: artık bağlantılı bloklar
        self.conv_block1 = ConvBlock(64, 128, use_residual=True)
        self.conv_block2 = ConvBlock(128, 256, use_residual=True)
        self.conv_block3 = ConvBlock(256, 512, use_residual=True)

        # Global ortalama pooling: özellik haritasını vektöre çevirir
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Sınıflandırma katmanları: tam bağlı katmanlar
        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

        self._initialize_weights()

    # Ağırlık başlatma: Conv katmanları Kaiming, Linear katmanlar Xavier
    def _initialize_weights(self):
        for m in self.modules():
            # Konvolüsyon katmanları: Kaiming normal başlatma
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

            # BatchNorm katmanları: ağırlık 1, bias 0
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

            # Linear katmanlar: Xavier uniform başlatma
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # İleri yayılım: özellik çıkarımı ve sınıflandırma
        x = self.initial_conv(x)      # Giriş: 128x128 -> ~32x32
        x = self.conv_block1(x)       # ~16x16
        x = self.conv_block2(x)       # ~8x8
        x = self.conv_block3(x)       # ~4x4

        x = self.global_pool(x)       # Global pooling
        x = x.view(x.size(0), -1)     # Vektöre dönüştür

        x = self.fc(x)                # Sınıflandırma
        return x

    def get_model_size(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable
