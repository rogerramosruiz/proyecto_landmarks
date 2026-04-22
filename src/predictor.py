import torch
from PIL import Image
from torchvision import transforms
from matplotlib import pyplot as plt


def get_classes(txt_path):
    with open(txt_path) as f:
        return f.read().split(',')

def imagen_tensor(img_path, device):
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        )
    ])
    input_image = Image.open(img_path).convert('RGB')
    input_tensor = preprocess(input_image)
    return input_tensor.unsqueeze(0).to(device)


def cargar_modelo(modelo_path, device):
    model = torch.jit.load(modelo_path)
    model.eval()
    if torch.cuda.is_available():
        model.to(device)
    return model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
mejor_modelo_path = 'models/transfer/mejor/modelo.pt' 
model = cargar_modelo(mejor_modelo_path, device)

def predict_landmarks(img_path, k):
    input_batch = imagen_tensor(img_path, device)

    with torch.no_grad():
        output = model(input_batch)

    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top_probs, top_indices = torch.topk(probabilities, k)
    return top_indices, top_probs 


def plot_image(img_path, predicciones):
    prediciones_ordenado = sorted(predicciones.items(), key=lambda x: x[1], reverse=True)
    
    clase, prob = prediciones_ordenado[0]
    
    fig, (ax1, ax2) = plt.subplots(figsize=(12, 5), ncols=2)
    
    display_img = Image.open(img_path).convert('RGB')
    ax1.imshow(display_img)
    ax1.axis('off')
    ax1.set_title(f"{clase}\n({prob:.2%})")
    
    clases_predecidas = [item[0] for item in prediciones_ordenado]
    probabilidades = [item[1] for item in prediciones_ordenado]
    
    ax2.barh(clases_predecidas, probabilidades, color='#0d98ba')
    ax2.set_xlabel('Probabilidad')
    ax2.set_title('Preidiciones')
    ax2.invert_yaxis()
    
    plt.tight_layout()
    plt.show()