
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from lab1_data import transform
from lab1_data import train_dataset
from lab1_data import test_dataset

batch_size = 256

train_loader = torch.utils.data.DataLoader(
    train_dataset,           
    batch_size=batch_size,   
    shuffle=True             
)


test_loader = torch.utils.data.DataLoader(
    test_dataset,           
    batch_size=batch_size,   
    shuffle=False             
)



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


criterion = nn.CrossEntropyLoss()


optimizer = optim.Adam(model.parameters(), lr=0.001)


num_epochs = 10

start_time = time.time()

for epoch in range(num_epochs):
    print(f"Епоха {epoch + 1}/{num_epochs}")
    
    model.train()
    
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    accuracy = 100 * correct / total
    print(f"Точність після епохи {epoch + 1}: {accuracy:.2f}%")

end_time = time.time()
total_time = end_time - start_time

model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        
        _, predicted = torch.max(outputs.data, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total
        
print(f"Точність моделі: {accuracy:.2f}%")
print(f"Час навчання моделі: {total_time:.3f} секунд")

torch.save(model.state_dict(), 'mnist_model.pth')
print("Модель успішно збережено")