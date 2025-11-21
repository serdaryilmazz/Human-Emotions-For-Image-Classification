# Eğitim ve değerlendirme fonksiyonları
import torch
import torch.nn as nn
from collections import defaultdict

# Tek epoch eğitim fonksiyonu
def train_one_epoch(model, train_loader, criterion, optimizer, device, max_grad_norm=1.0):
    """
    Tek epoch için eğitim gerçekleştirir.
    Döndürür: (epoch_loss, epoch_acc, class_accs)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    num_batches = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()

        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        optimizer.step()

        running_loss += loss.item()
        num_batches += 1

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        for i in range(labels.size(0)):
            label = labels[i].item()
            class_total[label] += 1
            if predicted[i] == labels[i]:
                class_correct[label] += 1

    epoch_loss = running_loss / num_batches if num_batches > 0 else 0.0
    epoch_acc = 100.0 * correct / total if total > 0 else 0.0

    class_accs = {cls: (100.0 * class_correct[cls] / class_total[cls] if class_total[cls] > 0 else 0.0)
                  for cls in class_total}

    return epoch_loss, epoch_acc, class_accs


# Model değerlendirme fonksiyonu (validation/test)
def evaluate_model(model, data_loader, criterion, device, return_predictions=False):
    """
    Modeli test/validation setinde değerlendirir.
    return_predictions=True ise tahminleri de döndürür.
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    num_batches = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            num_batches += 1

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if return_predictions:
                all_preds.extend(predicted.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

            for i in range(labels.size(0)):
                label = labels[i].item()
                class_total[label] += 1
                if predicted[i] == labels[i]:
                    class_correct[label] += 1

    epoch_loss = running_loss / num_batches if num_batches > 0 else 0.0
    epoch_acc = 100.0 * correct / total if total > 0 else 0.0

    class_accs = {cls: (100.0 * class_correct[cls] / class_total[cls] if class_total[cls] > 0 else 0.0)
                  for cls in class_total}

    if return_predictions:
        return epoch_loss, epoch_acc, class_accs, all_preds, all_labels
    return epoch_loss, epoch_acc, class_accs
