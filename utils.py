import cv2
import numpy as np

def resize_pad_maintain_aspect_ratio(image, target_size=28):
    """
    保持长宽比将图像缩放到 target_size，并填充黑边。
    解决数字 '1' 被拉伸变形的问题。
    """
    h, w = image.shape
    
    # 1. 计算缩放比例，让最长边缩放到 20 (留出边距)
    scale = 20.0 / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    # 2. 缩放图像
    resized_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # 3. 创建一个全黑的画布
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    
    # 4. 计算中心位置并粘贴
    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2
    canvas[top:top+new_h, left:left+new_w] = resized_image
    
    return canvas