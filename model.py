import torch
import torch.nn as nn

# 定义卷积神经网络
class HandWriteCNN(nn.Module):
    def __init__(self):
        super(HandWriteCNN, self).__init__()
        # 卷积层 1
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2) 
        
        # 卷积层 2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        
        # 全连接层
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10) 

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7) # 展平
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x