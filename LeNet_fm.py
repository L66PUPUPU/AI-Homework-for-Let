import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import io
import warnings
warnings.filterwarnings('ignore')
# 解决控制台输出中文乱码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 设置中文显示
#plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# -------------------------- 1. 数据导入及预处理 --------------------------
def main():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # 英文路径适配，确保数据存储路径为英文
    data_root = './data/fashion_mnist'
    os.makedirs(data_root, exist_ok=True)

    train_dataset = torchvision.datasets.FashionMNIST(
        root=data_root, train=True, download=True, transform=transform
    )
    val_dataset = torchvision.datasets.FashionMNIST(
        root=data_root, train=False, download=True, transform=transform
    )

    batch_size = 64
    num_workers = 0 if os.name == 'nt' else 2

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    classes = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

    # -------------------------- 2. LeNet模型构建 --------------------------
    class LeNet(nn.Module):
        def __init__(self):
            super(LeNet, self).__init__()
            self.c1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2)
            self.sig = nn.Sigmoid()
            self.s2 = nn.AvgPool2d(kernel_size=2, stride=2)
            self.c3 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
            self.s4 = nn.AvgPool2d(kernel_size=2, stride=2)

            self.flatten = nn.Flatten()
            self.f5 = nn.Linear(400, 120)
            self.f6 = nn.Linear(120, 84)
            self.f7 = nn.Linear(84, 10)

        def forward(self, x):
            x = self.sig(self.c1(x))
            x = self.s2(x)
            x = self.sig(self.c3(x))
            x = self.s4(x)
            x = self.flatten(x)
            x = self.f5(x)
            x = self.f6(x)
            x = self.f7(x)
            return x

    model = LeNet()

    # -------------------------- 3. 训练参数设置 --------------------------
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    num_epochs = 10

    # -------------------------- 4. 模型训练 --------------------------
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    print(f"Starting training, device: {device}")
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        running_train_loss = 0.0
        correct_train = 0
        total_train = 0
        for data in train_loader:
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
        
        train_loss = running_train_loss / len(train_loader)
        train_acc = 100 * correct_train / total_train
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # 验证阶段
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for data in val_loader:
                images, labels = data[0].to(device), data[1].to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                running_val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()
        
        val_loss = running_val_loss / len(val_loader)
        val_acc = 100 * correct_val / total_val
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        print(f'Epoch [{epoch+1}/{num_epochs}], '
              f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
              f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')

    print('Training completed!')
    # 确保模型保存路径为英文
    model_save_path = './lenet_fashion_mnist.pth'
    torch.save(model.state_dict(), model_save_path)

    # -------------------------- 5. 模型评估 --------------------------
    model.load_state_dict(torch.load(model_save_path))
    model.eval()
    class_correct = list(0. for _ in range(10))
    class_total = list(0. for _ in range(10))

    with torch.no_grad():
        for data in val_loader:
            images, labels = data[0].to(device), data[1].to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            c = (predicted == labels).squeeze()
            for i in range(len(labels)):
                label = labels[i]
                class_correct[label] += c[i].item()
                class_total[label] += 1

    print('\nClass Accuracy:')
    for i in range(10):
        print(f'{classes[i]}: {100 * class_correct[i] / class_total[i]:.2f}%')
    print(f'Overall Validation Accuracy: {100 * sum(class_correct) / sum(class_total):.2f}%')

    # -------------------------- 6. 结果可视化 --------------------------
    
    
    plt.rcParams['axes.unicode_minus'] = False

    # 绘制曲线
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(range(1, num_epochs+1), train_losses, label='Training Loss', color='blue')
    plt.plot(range(1, num_epochs+1), val_losses, label='Validation Loss', color='red')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training/Validation Loss Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(range(1, num_epochs+1), train_accs, label='Training Accuracy', color='blue')
    plt.plot(range(1, num_epochs+1), val_accs, label='Validation Accuracy', color='red')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy(%)')
    plt.title('Training/Validation Accuracy Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('train_val_curves.png', dpi=300)
    plt.show()

    # 展示预测示例
    dataiter = iter(val_loader)
    images, labels = next(dataiter)
    images, labels = images.to(device), labels.to(device)
    outputs = model(images)
    _, predicted = torch.max(outputs, 1)

    plt.figure(figsize=(12, 6))
    for i in range(8):
        plt.subplot(2, 4, i+1)
        img = images[i].cpu().numpy().squeeze() / 2 + 0.5
        plt.imshow(img, cmap='gray')
        plt.title(f'True: {classes[labels[i]]}\nPred: {classes[predicted[i]]}')
        plt.axis('off')

    plt.tight_layout()
    plt.savefig('predict_examples.png', dpi=300)
    plt.show()

if __name__ == '__main__':
    main()