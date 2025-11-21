# Veri yükleme ve preprocessing işlemleri
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Dataset
import os


class TransformDataset(Dataset):
    """
    Mevcut dataset'e transform uygulayan wrapper sınıf.
    random_split ile oluşturulan subset'lerle uyumludur.
    """
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform
    
    def __getitem__(self, index):
        image, label = self.dataset[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, label
    
    def __len__(self):
        return len(self.dataset)


def get_data_loaders(
    data_dir,
    batch_size=32,
    val_split=0.1,
    num_workers=None,
    image_size=128
):
    """
    Train, validation ve test DataLoader'larını oluşturur.

    Args:
        data_dir: train/ ve test/ klasörlerini içeren dizin
        batch_size: batch boyutu
        val_split: train setinden validation'a ayrılacak oran (0-1 arası)
        num_workers: DataLoader worker sayısı (None ise OS'e göre otomatik)
        image_size: görüntü boyutu (kare format)
    Returns:
        train_loader, val_loader, test_loader, class_names
    """

    # Worker sayısı: Windows'ta 0, diğerlerinde 2
    if num_workers is None:
        if os.name == "nt":      
            num_workers = 0
        else:                    
            num_workers = 2

    # Tekrarlanabilirlik için seed
    torch.manual_seed(42)

    # Normalizasyon değerleri: ImageNet standartları
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    # Veri dönüşümleri: eğitim için augmentation, test için sabit
    train_transforms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.2))
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # Test transformları: validation ile aynı (deterministik)
    test_transforms = val_transforms

    # Klasör varlık kontrolü
    train_dir = os.path.join(data_dir, "train")
    test_dir  = os.path.join(data_dir, "test")

    if not os.path.exists(train_dir):
        raise ValueError(f"Train klasörü bulunamadı: {train_dir}")
    if not os.path.exists(test_dir):
        raise ValueError(f"Test klasörü bulunamadı: {test_dir}")

    # Dataset'leri yükle: transform'lar sonra uygulanacak
    train_dataset_full = datasets.ImageFolder(train_dir, transform=None)
    test_dataset_full  = datasets.ImageFolder(test_dir, transform=None)

    class_names = train_dataset_full.classes
    print(f"\n[DATASET] Sınıflar: {class_names}")

    # Test sınıf indekslerini train ile hizala
    test_dataset_full.class_to_idx = train_dataset_full.class_to_idx

    print(f"[DATASET] Train örnek sayısı: {len(train_dataset_full)}")
    print(f"[DATASET] Test  örnek sayısı: {len(test_dataset_full)}")

    # Train setinden validation ayırma
    if val_split > 0.0:
        train_size = int((1.0 - val_split) * len(train_dataset_full))
        val_size   = len(train_dataset_full) - train_size

        generator = torch.Generator().manual_seed(42)
        train_subset, val_subset = random_split(
            train_dataset_full,
            [train_size, val_size],
            generator=generator
        )

        print(f"[DATASET] Train: {len(train_subset)}, Val: {len(val_subset)}, Test: {len(test_dataset_full)}")
    else:
        # Validation kullanılmayacak
        train_subset = train_dataset_full
        val_subset   = None
        print(f"[DATASET] Train: {len(train_subset)}, Val: 0, Test: {len(test_dataset_full)}")

    # Transform'ları uygula: TransformDataset ile sarma
    train_dataset = TransformDataset(train_subset, transform=train_transforms)
    test_dataset  = TransformDataset(test_dataset_full, transform=test_transforms)

    if val_subset is not None:
        val_dataset = TransformDataset(val_subset, transform=val_transforms)
    else:
        val_dataset = None

    # DataLoader'ları oluştur
    pin = torch.cuda.is_available()  # GPU varsa pin_memory aktif

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin
    )

    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin
        )
    else:
        val_loader = None

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin
    )

    return train_loader, val_loader, test_loader, class_names
