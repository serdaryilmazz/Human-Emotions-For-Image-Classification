# Ana eğitim scripti: model eğitimi ve değerlendirme
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import datasets
from collections import Counter
from model import EmotionCNN
from dataset_loader import get_data_loaders
from train import train_one_epoch, evaluate_model
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Eğitim parametreleri
DATA_DIR = './dataset'
BATCH_SIZE = 32
LEARNING_RATE = 5e-4
NUM_EPOCHS = 50
PATIENCE = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# DataLoader worker sayısı: None ise OS'e göre otomatik ayarlanır
NUM_WORKERS = None

# Tekrarlanabilirlik için seed ve cuDNN optimizasyonu
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


def plot_results(train_losses, val_losses, train_accs, val_accs, learning_rates=None):
    """Eğitim sonuçlarını görselleştirir"""
    epochs = range(1, len(train_losses) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Loss grafiği: eğitim ve validation kayıpları
    axes[0, 0].plot(epochs, train_losses, label='Training Loss', linewidth=2)
    axes[0, 0].plot(epochs, val_losses, label='Validation Loss', linewidth=2)
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Accuracy grafiği: eğitim ve validation doğrulukları
    axes[0, 1].plot(epochs, train_accs, label='Training Acc', linewidth=2)
    axes[0, 1].plot(epochs, val_accs, label='Validation Acc', linewidth=2)
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Learning rate grafiği: öğrenme oranı değişimi
    if learning_rates is not None and len(learning_rates) == len(train_losses):
        axes[1, 0].plot(epochs, learning_rates, linewidth=2)
        axes[1, 0].set_title('Learning Rate')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('LR')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)
    else:
        axes[1, 0].axis('off')

    # Kombine grafik: loss ve accuracy birlikte
    ax2 = axes[1, 1]
    ax2_twin = ax2.twinx()
    l1 = ax2.plot(epochs, train_losses, label='Train Loss', linewidth=2)
    l2 = ax2.plot(epochs, val_losses, label='Val Loss', linewidth=2)
    l3 = ax2_twin.plot(epochs, train_accs, '--', label='Train Acc', linewidth=2)
    l4 = ax2_twin.plot(epochs, val_accs, '--', label='Val Acc', linewidth=2)
    lines = l1 + l2 + l3 + l4
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc='center right')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2_twin.set_ylabel('Accuracy (%)')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_results.png', dpi=300, bbox_inches='tight')
    print("Grafik 'training_results.png' kaydedildi.")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, save_path='confusion_matrix.png'):
    """Karmaşıklık matrisini görselleştirir ve kaydeder"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title('Confusion Matrix')
    plt.ylabel('Gerçek Sınıf')
    plt.xlabel('Tahmin Edilen Sınıf')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix '{save_path}' kaydedildi.")
    plt.close()


def print_classification_report(y_true, y_pred, class_names):
    """
    Detaylı sınıflandırma raporunu yazdırır
    """
    print("\n" + "=" * 60)
    print("DETAYLI SINIFLANDIRMA RAPORU")
    print("=" * 60)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)
    print("=" * 60 + "\n")


def main():
    print("=" * 60)
    print("DUYGU TANIMA - EĞİTİM")
    print("=" * 60)
    print(f"Cihaz: {DEVICE}")
    if torch.cuda.is_available():
        try:
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        except Exception:
            pass
    print("=" * 60)

    # Dataset klasör kontrolü
    train_dir = os.path.join(DATA_DIR, 'train')
    test_dir = os.path.join(DATA_DIR, 'test')
    if not os.path.exists(DATA_DIR) or not os.path.exists(train_dir) or not os.path.exists(test_dir):
        print(f"HATA: '{DATA_DIR}/train' ve '{DATA_DIR}/test' klasörlerini kontrol et.")
        return

    # Veri yükleyicileri oluştur
    train_loader, val_loader, test_loader, class_names = get_data_loaders(
        DATA_DIR,
        batch_size=BATCH_SIZE,
        val_split=0.1,
        num_workers=NUM_WORKERS
    )

    # Model oluştur ve cihaza taşı
    model = EmotionCNN(num_classes=len(class_names)).to(DEVICE)

    total_params, trainable_params = model.get_model_size()
    print(f"\nModel - Toplam parametre: {total_params:,}, Eğitilebilir: {trainable_params:,}")

    # Sınıf ağırlıkları: dengesiz veri seti için hesaplanır
    train_dataset_temp = datasets.ImageFolder(root=train_dir, transform=None)
    class_counts = Counter(train_dataset_temp.targets)
    total_samples = sum(class_counts.values())

    class_weights = []
    for i in range(len(class_names)):
        cnt = class_counts.get(i, 0)
        if cnt > 0:
            weight = total_samples / (len(class_names) * cnt)
        else:
            weight = 1.0
        class_weights.append(weight)

    class_weights_tensor = torch.FloatTensor(class_weights).to(DEVICE)
    print("\nSınıf ağırlıkları:")
    for name, w in zip(class_names, class_weights):
        print(f"  {name}: {w:.3f}")

    # Kayıp fonksiyonu: sınıf ağırlıklı CrossEntropyLoss + label smoothing
    criterion = nn.CrossEntropyLoss(
        weight=class_weights_tensor,
        label_smoothing=0.1
    )

    # Optimizer ve learning rate scheduler
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.7,
        patience=5,
        min_lr=1e-6
    )

    # Eğitim takip değişkenleri
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    learning_rates = []

    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0

    print("\nEĞİTİM BAŞLIYOR...")
    for epoch in range(NUM_EPOCHS):
        # Eğitim aşaması
        train_loss, train_acc, train_class_accs = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE
        )

        # Validation aşaması
        if val_loader is not None:
            val_loss, val_acc, val_class_accs = evaluate_model(
                model, val_loader, criterion, DEVICE
            )
        else:
            val_loss, val_acc, val_class_accs = 0.0, 0.0, {}

        # Learning rate güncelleme
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        learning_rates.append(current_lr)

        print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]")
        print(f"  Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"  Train Acc:  {train_acc:.2f}% | Val Acc:  {val_acc:.2f}%")
        print(f"  LR: {current_lr:.6f}", end='')
        if old_lr != current_lr:
            print(f" (↓ {old_lr:.6f} -> {current_lr:.6f})")
        else:
            print()

        # En iyi modeli kaydetme: validation accuracy'ye göre
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            patience_counter = 0
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'class_names': class_names
            }, 'best_emotion_model.pth')
            print(f"  ✓ Yeni en iyi model kaydedildi (Val Acc: {val_acc:.2f}%)")
        else:
            patience_counter += 1
            print(f"  Patience: {patience_counter}/{PATIENCE}")

        # Early stopping: iyileşme yoksa durdur
        if patience_counter >= PATIENCE:
            print(f"\nEarly stopping: {PATIENCE} epoch boyunca iyileşme yok.")
            break

    print("\nEĞİTİM TAMAMLANDI")
    print(f"En iyi Val Acc: {best_val_acc:.2f}% (Epoch {best_epoch})")

    # En iyi modeli yükle ve test setinde değerlendir
    if not os.path.exists('best_emotion_model.pth'):
        print("Uyarı: 'best_emotion_model.pth' bulunamadı. Test atlanıyor.")
        return

    checkpoint = torch.load('best_emotion_model.pth', map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Test değerlendirmesi
    test_loss, test_acc, test_class_accs, y_pred, y_true = evaluate_model(
        model, test_loader, criterion, DEVICE, return_predictions=True
    )

    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2f}%")

    print("\nSınıf Bazlı Test Doğrulukları:")
    for idx, name in enumerate(class_names):
        acc = test_class_accs.get(idx, None)
        if acc is not None:
            print(f"  {name}: {acc:.2f}%")

    # Sonuçları görselleştir ve kaydet
    plot_confusion_matrix(y_true, y_pred, class_names)
    print_classification_report(y_true, y_pred, class_names)
    plot_results(train_losses, val_losses, train_accs, val_accs, learning_rates)

    print("\nTüm sonuçlar kaydedildi.")


if __name__ == '__main__':
    main()
