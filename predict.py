# Tahmin scripti: eğitilmiş model ile görüntü tahmini
import os
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from model import EmotionCNN
import traceback

# Tahmin parametreleri
MODEL_PATH = "best_emotion_model.pth"

# Normalizasyon değerleri: eğitimde kullanılan ile aynı olmalı
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]


def load_model(device):
    """
    Kaydedilmiş modeli ve sınıf isimlerini yükler.
    """

    if not os.path.exists(MODEL_PATH):
        print("\n HATA: Model dosyası bulunamadı!")
        print("   Önce 'python main.py' ile modeli eğitmelisin.\n")
        return None, None

    checkpoint = torch.load(MODEL_PATH, map_location=device)

    # Sınıf isimlerini checkpoint'ten al
    class_names = checkpoint.get("class_names", None)
    if class_names is None:
        print("Uyarı: class_names bulunamadı, varsayılan set kullanılacak.")
        class_names = ['anger', 'fear', 'happy', 'neutral', 'sad', 'surprised']

    # Model yapısını oluştur
    model = EmotionCNN(num_classes=len(class_names)).to(device)

    # Model ağırlıklarını yükle
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()  # Değerlendirme modu
    return model, class_names


def predict_image(image_path, top_k=3, show_probabilities=True):
    """
    Tek bir görüntü için duygu tahmini yapar.
    """

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Modeli yükle
    model, class_names = load_model(device)
    if model is None:
        return None, None, None

    # Görüntü dönüşümleri: eğitimdeki test transformları ile aynı
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    try:
        if not os.path.exists(image_path):
            print(f"\nHATA: '{image_path}' bulunamadı!\n")
            return None, None, None

        # Görüntüyü yükle ve RGB formatına çevir
        image = Image.open(image_path).convert("L")
        image = image.convert("RGB")

        # Görüntüyü tensor'e dönüştür ve batch boyutu ekle
        image_tensor = transform(image).unsqueeze(0).to(device)

        # Tahmin yap: gradient hesaplaması kapalı
        with torch.no_grad():
            outputs = model(image_tensor)
            probs = F.softmax(outputs, dim=1)

            # En yüksek olasılıklı sınıf
            _, pred_idx = torch.max(outputs, 1)
            predicted_class = class_names[pred_idx.item()]
            confidence = probs[0][pred_idx.item()].item() * 100

            # Top-K tahmin: en yüksek K olasılık
            top_k = min(top_k, len(class_names))
            top_probs, top_indices = torch.topk(probs, k=top_k)

        # Sonuçları ekrana yazdır
        print("\n" + "=" * 60)
        print("DUYGU TAHMİN SONUÇLARI")
        print("=" * 60)
        print(f"Dosya: {image_path}")
        print(f"\nEn Yüksek Tahmin:")
        print(f"Duygu: {predicted_class.upper()}")
        print(f"Güven: {confidence:.2f}%")

        if show_probabilities and top_k > 1:
            print(f"\nTop-{top_k} Tahmin:")
            for i in range(top_k):
                cls_index = top_indices[0][i].item()
                cls_prob = top_probs[0][i].item() * 100
                print(f"   {i+1}. {class_names[cls_index].upper():<10} {cls_prob:.2f}%")

        print("=" * 60 + "\n")

        return predicted_class, confidence, probs[0].cpu().numpy()

    except Exception as e:
        print("\nResim işlenirken hata oluştu:")
        print(e)
        traceback.print_exc()
        return None, None, None


def predict_batch(image_paths, top_k=3):
    """Birden fazla görüntü için toplu tahmin yapar"""
    results = []
    for img_path in image_paths:
        print("\n" + "=" * 60)
        print(f"İşleniyor: {img_path}")
        print("=" * 60)
        result = predict_image(img_path, top_k=top_k)
        results.append((img_path, result))
    return results


# Test scripti: doğrudan çalıştırıldığında örnek tahmin yapar
if __name__ == "__main__":
    resim = "predict_test_datas/anger1.jpg"
    predict_image(resim, top_k=3)
