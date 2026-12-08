
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

import time

from lab1_data import transform
from lab1_data import train_dataset
from lab1_data import test_dataset

batch_size = 64


train_loader = torch.utils.data.DataLoader(
    train_dataset,           
    batch_size=batch_size,   
    shuffle=True             
)


test_loader = torch.utils.data.DataLoader(
    train_dataset,           
    batch_size=batch_size,   
    shuffle=False             
)



class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
    
    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x

model = SimpleNet()


criterion = nn.CrossEntropyLoss()


optimizer = optim.Adam(model.parameters(), lr=0.0001)


num_epochs = 1


for epoch in range(num_epochs):
    print(f"Епоха {epoch + 1}/{num_epochs}")
    
    model.train()
    
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
#Зробити так щоб виводилося на скільки відсотків модель навчилась , та скільки навчання зайняло часу


#тут треба реалізувати подбіну логіку для тестових даних , за приклад візьміть логіку для навчання (код вище)
model.eval()


with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images)
        
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        
#Вивести точність моделі на тестових даних у відсотках

#Зберегти модель у файл 'mnist_model.pth'

