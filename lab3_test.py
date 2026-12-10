
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

from lab1_data import transform
from lab2_train import device

class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 10)
    
    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        
        return x

model = SimpleNet().to(device)

model.load_state_dict(torch.load(
    "mnist_model.pth",
    map_location=device,
    weights_only=True
))

def load_image(image_path):
    img = Image.open(image_path)
    original_img = img.convert("RGB")

    img = img.convert("L")
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    img = ImageOps.invert(img)

    img_tensor = transform(img)
    img_tensor = img_tensor.unsqueeze(0)

    return img_tensor, original_img, img

def predict(image_path):
    img_tensor, original_img, processed_img = load_image(image_path)

    img_tensor = img_tensor.to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = F.softmax(outputs, dim=1)

        predicted_digit = torch.argmax(probabilities, dim=1).item()

    probabilities = probabilities.cpu().numpy()[0]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(original_img)
    axes[0].set_title("Оригінальне зображення")
    axes[0].axis("off")

    axes[1].imshow(processed_img, cmap="gray")
    axes[1].set_title("Після трансформації")
    axes[1].axis("off")

    fig.suptitle(
        f"Передбачена цифра: {predicted_digit} "
        f"({probabilities[predicted_digit] * 100:.2f}%)"
    )

    plt.tight_layout()
    plt.show()

    for digit, probability in enumerate(probabilities):
        print(f"{digit}: {probability * 100:.2f}%")

if __name__ == "__main__":
    predict("my_digit.png")