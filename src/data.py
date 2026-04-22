from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
import os

def cargar_dataset(dataset_path, train_batch_size = 64, test_batch_size = 32):
    train_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224),
        # Flip
        transforms.RandomHorizontalFlip(p=0.5),
        # Rotaciones
        transforms.RandomRotation(15),
        # Cambios de color
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        # Normalización con valores de ImageNet
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_path = os.path.join(dataset_path, 'train')
    test_path = os.path.join(dataset_path, 'test')

    dataset = datasets.ImageFolder(root=train_path, transform=train_transforms)
    test_dataset = datasets.ImageFolder(root=test_path, transform=test_transforms)

    # Separar el dataset trian en train y validation
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=test_batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False)

    print(f"Train imagenes: {len(train_dataset)}")
    print(f"Validation imagenes: {len(val_dataset)}")
    print(f"Test imagenes: {len(val_dataset)}")

    print(f"Total clases: {dataset.classes}")

    return train_loader, val_loader, test_loader, dataset