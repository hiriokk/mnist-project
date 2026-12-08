
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageOps
import matplotlib.pyplot as plt


#Тут має бути Код з другого файлу для визначення моделі

#Завантажити модель, яку ви навчали в другому файлі

# Переводимо модель у режим оцінки


def load_image(image_path):
    img = Image.open(image_path)
    img = img.convert('L')
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    img = ImageOps.invert(img)
#тут треба код трансормації як в інших файлах

    img_tensor = transform(img)
    img_tensor = img_tensor.unsqueeze(0)
    return img_tensor, img

def predict(image_path):
    img_tensor, original_img = load_image(image_path)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = F.softmax(outputs, dim=1)
        predicted_digit = torch.argmax(probabilities, dim=1).item()

        print(f"Передбачена цифра: {predicted_digit}\n")
#Зробити так, щоб за допомогою matplotlib показувалась оригінальна картинка , та ваша перетворена картинка (після трансформації) , а також у процентах відповідь нейромережі, щоб це не дивитись в консолі

if __name__ == "__main__":
    predict("my_digit.png")