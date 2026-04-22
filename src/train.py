import torch 
import os
import matplotlib.pyplot as plt

def train(model, train_loader, test_loader, device, optimizer, criterion, save_dir, epochs = 30):

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_loss = float('inf')
    save_epoch = os.path.join(save_dir, 'epoch')
    save_mejor = os.path.join(save_dir, 'mejor')

    os.makedirs(save_epoch, exist_ok=True)
    os.makedirs(save_mejor, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        running_loss, correct = 0.0, 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data)
        
        # Calculate epoch training metrics
        epoch_train_loss = running_loss / len(train_loader.dataset)
        epoch_train_acc = correct.double() / len(train_loader.dataset)
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)

        model.eval()
        val_running_loss, val_correct = 0.0, 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                val_running_loss += criterion(outputs, labels).item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == labels.data)
                
        # Calculate epoch validation metrics
        avg_val_loss = val_running_loss / len(test_loader.dataset)
        avg_val_acc = val_correct.double() / len(test_loader.dataset)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(avg_val_acc)

        print(f"Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} Acc: {avg_val_acc:.4f}")

        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), os.path.join(save_epoch, f'{epoch + 1}.pth')   )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.jit.save(torch.jit.script(model), os.path.join(save_mejor,  "modelo.pt"))
            print(f"---- Mejor modeo guardado {epoch + 1} ----")

    return history


def plot_entrenamiento(history):
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 5))

    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)

    train_acc = [acc.item() if hasattr(acc, 'item') else acc for acc in history['train_acc']]
    val_acc = [acc.item() if hasattr(acc, 'item') else acc for acc in history['val_acc']]
    
    plt.plot(epochs, train_acc, label='Train Acc')
    plt.plot(epochs, val_acc, label='Val Acc')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show() 


def validar(model, test_dataloader, device):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad(): 
        for images, labels in test_dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total

    return accuracy