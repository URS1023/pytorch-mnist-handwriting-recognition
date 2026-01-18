import torch
import cv2
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from model import HandWriteCNN       # 导入模型结构
from utils import resize_pad_maintain_aspect_ratio # 导入预处理工具

def predict_two_digit_image(image_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. 加载模型结构
    model = HandWriteCNN().to(device)
    
    # 2. 加载训练好的权重 (确保你已经运行过 train.py)
    try:
        model.load_state_dict(torch.load('mnist_cnn_model.pth', map_location=device, weights_only=True))
    except FileNotFoundError:
        print("错误：找不到模型文件 'mnist_cnn_model.pth'。请先运行 train.py！")
        return

    model.eval() # 切换到评估模式

    # 3. 读取图片
    img_original = cv2.imread(image_path)
    if img_original is None:
        print(f"无法读取图片: {image_path}")
        return

    # 4. 图像预处理：灰度 -> 二值化
    gray = cv2.cvtColor(img_original, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 5. 寻找轮廓 (数字切割)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 筛选轮廓
    digit_rects = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > 5 and h > 10: 
            digit_rects.append((x, y, w, h))
    
    # 按左到右排序
    digit_rects.sort(key=lambda x: x[0])

    if len(digit_rects) < 1:
        print(f"{image_path}: 未检测到数字！")
        return

    results = []
    
    # 准备可视化
    plt.figure(figsize=(10, 4))
    plt.subplot(1, len(digit_rects)+1, 1)
    plt.imshow(cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB))
    plt.title("Original")
    plt.axis('off')

    # 6. 遍历切割出的数字
    for i, (x, y, w, h) in enumerate(digit_rects):
        # 切割 ROI (Region of Interest)
        pad = 10
        roi = thresh[max(0, y-pad):min(thresh.shape[0], y+h+pad), 
                     max(0, x-pad):min(thresh.shape[1], x+w+pad)]
        
        # === 关键修正：使用 utils.py 中的函数进行保持比例缩放 ===
        roi_processed = resize_pad_maintain_aspect_ratio(roi)

        # 转为 Tensor
        roi_tensor = transforms.ToTensor()(roi_processed)
        roi_tensor = transforms.Normalize((0.5,), (0.5,))(roi_tensor)
        roi_tensor = roi_tensor.unsqueeze(0).to(device)

        # 预测
        with torch.no_grad():
            output = model(roi_tensor)
            _, predicted = torch.max(output, 1)
            digit = predicted.item()
            results.append(str(digit))

        # 显示处理后的样子
        plt.subplot(1, len(digit_rects)+1, i+2)
        plt.imshow(roi_processed, cmap='gray')
        plt.title(f"Pred: {digit}")
        plt.axis('off')

    final_result = "".join(results)
    print(f"图片 {image_path} 识别结果: {final_result}")
    plt.show()

if __name__ == "__main__":
    # 在这里填入你拍摄的测试图片文件名
    test_images = ['Test1.jpg', 'Test2.png'] 
    
    print("开始进行手写测试...")
    for img_file in test_images:
        predict_two_digit_image(img_file)