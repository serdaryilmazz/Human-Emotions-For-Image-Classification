# Duygu Tanıma Projesi (Emotion Recognition)

Bu proje, yüz görüntülerinden duyguları tanımlamak için derin öğrenme (deep learning) kullanarak geliştirilmiş bir CNN (Convolutional Neural Network) modelidir.

## 📋 İçindekiler

- [Özellikler](#özellikler)
- [Proje Yapısı](#proje-yapısı)
- [Kurulum](#kurulum)
- [Veri Seti Hazırlama](#veri-seti-hazırlama)
- [Kullanım](#kullanım)
- [Model Mimarisi](#model-mimarisi)
- [Eğitim Parametreleri](#eğitim-parametreleri)
- [Sonuçlar](#sonuçlar)
- [Gereksinimler](#gereksinimler)

## ✨ Özellikler

- **Gelişmiş CNN Mimarisi**: Residual bloklar ve SE (Squeeze-and-Excitation) blokları içeren derin öğrenme modeli
- **Veri Artırma (Data Augmentation)**: Modelin genelleme yeteneğini artırmak için çeşitli transformasyonlar
- **Early Stopping**: Overfitting'i önlemek için otomatik durdurma mekanizması
- **Learning Rate Scheduling**: Dinamik öğrenme oranı ayarlama
- **Sınıf Ağırlıkları**: Dengesiz veri setleri için otomatik ağırlık hesaplama
- **Kapsamlı Değerlendirme**: Confusion matrix, classification report ve görselleştirmeler
- **Tahmin Modülü**: Eğitilmiş model ile tek veya toplu görüntü tahmini

## 📁 Proje Yapısı

```
Derin Öğrenme Github/
│
├── dataset/                    # Veri seti klasörü
│   ├── train/                  # Eğitim görüntüleri (her duygu için alt klasör)
│   └── test/                   # Test görüntüleri (her duygu için alt klasör)
│
├── predict_test_datas/         # Tahmin için test görüntüleri
│
├── main.py                     # Ana eğitim scripti
├── model.py                    # CNN model mimarisi
├── train.py                    # Eğitim ve değerlendirme fonksiyonları
├── predict.py                  # Tahmin scripti
├── dataset_loader.py           # Veri yükleme ve preprocessing
├── best_emotion_model.pth      # Eğitilmiş model dosyası
├── requirements.txt            # Python bağımlılıkları
└── README.md                   # Bu dosya
```

## 🚀 Kurulum

1. **Repository'yi klonlayın veya indirin**

2. **Python sanal ortamı oluşturun (önerilir)**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Gerekli paketleri yükleyin**
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Veri Seti Hazırlama

Veri setinizi aşağıdaki yapıda organize edin:

```
dataset/
├── train/
│   ├── anger/          # Öfke görüntüleri
│   ├── fear/           # Korku görüntüleri
│   ├── happy/          # Mutlu görüntüler
│   ├── neutral/        # Nötr görüntüler
│   ├── sad/            # Üzgün görüntüler
│   └── surprised/      # Şaşkın görüntüler
│
└── test/
    ├── anger/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprised/
```

**Not**: Sınıf isimleri klasör adlarından otomatik olarak alınır. Farklı sınıf isimleri kullanabilirsiniz.

## 💻 Kullanım

### Model Eğitimi

Modeli eğitmek için `main.py` dosyasını çalıştırın:

```bash
python main.py
```

Eğitim sırasında:
- Her epoch için eğitim ve validation metrikleri gösterilir
- En iyi model otomatik olarak `best_emotion_model.pth` olarak kaydedilir
- Eğitim sonunda test seti üzerinde değerlendirme yapılır
- Aşağıdaki görselleştirmeler oluşturulur:
  - `training_results.png`: Eğitim/validation loss ve accuracy grafikleri
  - `confusion_matrix.png`: Karmaşıklık matrisi

### Tahmin Yapma

Tek bir görüntü için tahmin:

```python
from predict import predict_image

# Tek görüntü tahmini
predicted_class, confidence, probabilities = predict_image("path/to/image.jpg", top_k=3)
```

Veya `predict.py` dosyasını doğrudan çalıştırabilirsiniz:

```bash
python predict.py
```

**Not**: `predict.py` dosyasındaki `resim` değişkenini kendi görüntü yolunuzla değiştirin.

### Toplu Tahmin

Birden fazla görüntü için toplu tahmin:

```python
from predict import predict_batch

image_paths = ["image1.jpg", "image2.jpg", "image3.jpg"]
results = predict_batch(image_paths, top_k=3)
```

## 🏗️ Model Mimarisi

Model, aşağıdaki bileşenlerden oluşur:

### 1. **Initial Convolution Block**
- 7x7 konvolüsyon, stride=2
- Batch normalization ve ReLU aktivasyonu
- Max pooling

### 2. **Residual Blocks with SE Attention**
- 3 adet residual blok (128, 256, 512 kanal)
- Her blokta SE (Squeeze-and-Excitation) mekanizması
- Skip connections (artık bağlantılar)

### 3. **Classification Head**
- Global average pooling
- 3 katmanlı fully connected network
- Dropout (0.4 ve 0.3) ile regularizasyon
- Batch normalization

### Model Özellikleri:
- **Giriş boyutu**: 128x128x3 (RGB görüntü)
- **Çıkış**: Duygu sınıfları (varsayılan: 6 sınıf)
- **Parametre sayısı**: Model boyutuna göre değişir

## ⚙️ Eğitim Parametreleri

`main.py` dosyasında ayarlanabilir parametreler:

```python
DATA_DIR = './dataset'           # Veri seti klasörü
BATCH_SIZE = 32                  # Batch boyutu
LEARNING_RATE = 5e-4            # Başlangıç öğrenme oranı
NUM_EPOCHS = 50                  # Maksimum epoch sayısı
PATIENCE = 10                    # Early stopping patience
```

### Optimizasyon Ayarları:
- **Optimizer**: AdamW (weight decay=0.01)
- **Loss Function**: CrossEntropyLoss (sınıf ağırlıklı + label smoothing=0.1)
- **Scheduler**: ReduceLROnPlateau (factor=0.7, patience=5)
- **Gradient Clipping**: max_norm=1.0

### Data Augmentation:
- Random resized crop (scale: 0.85-1.0)
- Random horizontal flip (p=0.5)
- Random rotation (±10°)
- Color jitter (brightness, contrast, saturation: 0.2)
- Random erasing (p=0.15)

## 📈 Sonuçlar

Eğitim tamamlandığında aşağıdaki çıktılar oluşturulur:

1. **Konsol Çıktıları**:
   - Her epoch için detaylı metrikler
   - Sınıf bazlı doğruluk oranları
   - Classification report (precision, recall, F1-score)

2. **Görselleştirmeler**:
   - `training_results.png`: Eğitim süreci grafikleri
   - `confusion_matrix.png`: Karmaşıklık matrisi

3. **Model Dosyası**:
   - `best_emotion_model.pth`: En iyi validation accuracy'ye sahip model

## 📦 Gereksinimler

- Python 3.7+
- PyTorch 2.0.0+
- torchvision 0.15.0+
- Pillow 9.0.0+
- matplotlib 3.5.0+
- scikit-learn 1.0.0+
- seaborn 0.12.0+
- numpy 1.21.0+

Tüm bağımlılıklar `requirements.txt` dosyasında listelenmiştir.

## 🔧 Özelleştirme

### Farklı Sınıf Sayısı

Modeli farklı sayıda duygu sınıfı için kullanmak için:

```python
# model.py veya main.py'de
model = EmotionCNN(num_classes=7)  # 7 sınıf için
```

### Farklı Görüntü Boyutu

Görüntü boyutunu değiştirmek için `dataset_loader.py` dosyasında:

```python
train_loader, val_loader, test_loader, class_names = get_data_loaders(
    DATA_DIR,
    batch_size=BATCH_SIZE,
    image_size=224  # 224x224 için
)
```

Ve `model.py` dosyasındaki `initial_conv` katmanlarını buna göre ayarlayın.

## 📝 Notlar

- Model GPU kullanımını otomatik olarak algılar (CUDA varsa)
- Windows'ta `num_workers=0` otomatik olarak ayarlanır
- Eğitim sırasında tekrarlanabilirlik için seed değeri (42) kullanılır
- Validation seti train setinden %10 oranında otomatik ayrılır

## 🤝 Katkıda Bulunma

Bu projeyi geliştirmek için:
1. Fork edin
2. Feature branch oluşturun (`git checkout -b feature/AmazingFeature`)
3. Değişikliklerinizi commit edin (`git commit -m 'Add some AmazingFeature'`)
4. Branch'inizi push edin (`git push origin feature/AmazingFeature`)
5. Pull Request oluşturun

## 📄 Lisans

Bu proje eğitim amaçlı geliştirilmiştir.

## 👤 Yazar

Proje geliştiricisi tarafından oluşturulmuştur.

---

**İyi çalışmalar! 🚀**

