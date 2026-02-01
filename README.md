深度学习目标检测算法yolov8训练 无人机海上目标救援数据集 通过训练无人机溺水数据集的权重 推理识别检测无人机海上人的目标检测算法训练 开发和测试水上救援相关的AI算法
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7678da4d214d473f836a105503de682f.jpeg)

@[toc]
以下文字及代码仅供参考学习使用。

数据集描述 ：

****无人机海上目标救援数据集，包含大量海上场景图片
图片清晰，适合用于无人机海上人的目标检测算法训练
可用于开发和测试水上救援相关的AI算法  一类别 为海上人员**json格式**![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d7617ccbf6024f45b9a7095b7c61b543.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1b60040cf7c6460abb4fa06818e4526d.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/66b3f6e1d7394cd0b298233a89d092bb.png)
# 无人机海上目标救援检测系统的构建
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/14aafc3af1c44977b489eab2fec92cc0.jpeg)

## 环境搭建

### 1. 安装CUDA驱动
```bash
nvidia-smi
```

### 2. 安装Anaconda
从官网下载并安装 [Anaconda](https://www.anaconda.com/products/distribution)

### 3. 创建Python虚拟环境
```bash
conda create --name yolov8 python=3.9
conda activate yolov8
```

### 4. 安装依赖项
```bash
pip install torch torchvision torchaudio
pip install ultralytics
pip install opencv-python
pip install numpy
pip install matplotlib
pip install labelme
pip install json
```

## 数据集准备与转换

假设同学你的数据集结构如下：
```
sea_rescue_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── annotations/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### 将JSON标注转换为YOLO格式
```python
import os
import json
import cv2

def convert_bbox(img_size, bbox):
    """将标注框转换为YOLO格式"""
    dw = 1./img_size[0]
    dh = 1./img_size[1]
    x = (bbox[0] + bbox[2]/2) * dw
    y = (bbox[1] + bbox[3]/2) * dh
    w = bbox[2] * dw
    h = bbox[3] * dh
    return [x, y, w, h]

def create_label_files(json_dir, img_dir, output_dir, class_mapping):
    """创建YOLO标签文件"""
    for json_file in os.listdir(json_dir):
        if json_file.endswith('.json'):
            with open(os.path.join(json_dir, json_file), 'r') as f:
                data = json.load(f)
                
            img_path = os.path.join(img_dir, data['imagePath'])
            if not os.path.exists(img_path):
                continue
                
            img = cv2.imread(img_path)
            h, w = img.shape[:2]
            
            with open(os.path.join(output_dir, json_file.replace('.json', '.txt')), 'w') as out_f:
                for shape in data['shapes']:
                    if shape['label'] not in class_mapping:
                        continue
                        
                    cls_id = class_mapping[shape['label']]
                    points = shape['points']
                    
                    # 计算边界框
                    x_coords = [p[0] for p in points]
                    y_coords = [p[1] for p in points]
                    xmin, xmax = min(x_coords), max(x_coords)
                    ymin, ymax = min(y_coords), max(y_coords)
                    bbox = [xmin, ymin, xmax-xmin, ymax-ymin]
                    
                    # 转换为YOLO格式
                    yolo_bbox = convert_bbox((w, h), bbox)
                    out_f.write(f"{cls_id} {' '.join(map(str, yolo_bbox))}\n")

# 定义类别映射
class_mapping = {
    "person": 0,       # 海上遇险人员
    "life_raft": 1,    # 救生筏
    "boat": 2          # 船只
}

# 转换训练、验证和测试集的标注文件
create_label_files('sea_rescue_dataset/annotations/train', 'sea_rescue_dataset/images/train', 'sea_rescue_dataset/labels/train', class_mapping)
create_label_files('sea_rescue_dataset/annotations/val', 'sea_rescue_dataset/images/val', 'sea_rescue_dataset/labels/val', class_mapping)
create_label_files('sea_rescue_dataset/annotations/test', 'sea_rescue_dataset/images/test', 'sea_rescue_dataset/labels/test', class_mapping)
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f0cc7f129f0a46fbb872e9758f6f3db4.jpeg)

### 创建data.yaml文件
```yaml
train: ./sea_rescue_dataset/images/train
val: ./sea_rescue_dataset/images/val
test: ./sea_rescue_dataset/images/test

nc: 1
names: ['person']
```

## 使用YOLOv8训练模型

### 调用官方预训练模型进行训练
```python
from ultralytics import YOLO

# 加载官方预训练的YOLOv8模型
model = YOLO('yolov8s.pt')  # 可以选择yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt

# 开始训练
results = model.train(
    data='path/to/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='sea_rescue_yolov8s',
    pretrained=True,
    optimizer='AdamW',  # 使用AdamW优化器更适合迁移学习
    lr0=1e-3,           # 初始学习率
    lrf=1e-4,           # 最终学习率
    momentum=0.937,     # 动量参数
    weight_decay=0.0005,# 权重衰减
    warmup_epochs=3,    # 预热期
    patience=10         # 早停耐心值
)

# 验证模型
metrics = model.val()

# 导出模型
model.export(format='onnx')
```

## 模型推理代码

### 单张图片推理
```python
from ultralytics import YOLO
import cv2

# 加载训练好的模型
model = YOLO('runs/detect/sea_rescue_yolov8s/weights/best.pt')

# 对单张图片进行预测
image_path = 'sea_rescue_dataset/images/test/example.jpg'
results = model(image_path)

# 显示结果
for result in results:
    boxes = result.boxes.cpu().numpy()
    img = cv2.imread(image_path)
    
    for box in boxes:
        r = box.xyxy
        confidence = box.conf[0]
        cls_id = int(box.cls[0])
        
        # 绘制边界框
        cv2.rectangle(img, (int(r[0]), int(r[1])), (int(r[2]), int(r[3])), (0, 255, 0), 2)
        
        # 添加标签和置信度
        label = f"{result.names[cls_id]} {confidence:.2f}"
        cv2.putText(img, label, (int(r[0]), int(r[1]) - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # 显示图像
    cv2.imshow('Detection Result', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
```

### 批量图片推理
```python
import os
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/sea_rescue_yolov8s/weights/best.pt')

# 设置测试图片目录
test_dir = 'sea_rescue_dataset/images/test'
output_dir = 'detection_results'

os.makedirs(output_dir, exist_ok=True)

# 对目录下所有图片进行推理
for img_file in os.listdir(test_dir):
    if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
        image_path = os.path.join(test_dir, img_file)
        results = model(image_path)
        
        # 处理结果
        for result in results:
            annotated_img = result.plot()
            output_path = os.path.join(output_dir, img_file)
            cv2.imwrite(output_path, annotated_img)
            
print(f"批量推理完成，结果已保存到 {output_dir}")
```

## 海上目标检测系统功能说明

### 实时视频流检测系统
```python
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/sea_rescue_yolov8s/weights/best.pt')

class SeaRescueDetectionSystem:
    def __init__(self, root):
        self.root = root
        self.root.title("无人机海上目标检测系统")
        
        # 视频显示区域
        self.video_frame = tk.Frame(root)
        self.video_frame.pack(side=tk.LEFT, padx=10, pady=10)
        
        self.video_label = tk.Label(self.video_frame)
        self.video_label.pack()
        
        # 控制按钮区域
        self.control_frame = tk.Frame(root)
        self.control_frame.pack(side=tk.LEFT, padx=10, pady=10)
        
        self.start_button = tk.Button(self.control_frame, text="开始检测", command=self.start_detection)
        self.start_button.pack(pady=5)
        
        self.stop_button = tk.Button(self.control_frame, text="停止检测", command=self.stop_detection, state=tk.DISABLED)
        self.stop_button.pack(pady=5)
        
        self.select_video_button = tk.Button(self.control_frame, text="选择视频文件", command=self.select_video)
        self.select_video_button.pack(pady=5)
        
        # 检测结果统计区域
        self.stats_frame = tk.Frame(root)
        self.stats_frame.pack(side=tk.RIGHT, padx=10, pady=10)
        
        self.stats_title = tk.Label(self.stats_frame, text="实时检测结果")
        self.stats_title.pack()
        
        # 初始化统计数据
        self.class_counts = {}
        self.labels = {}
        
        # 创建各类别的统计标签
        colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255)]
        for i, class_name in enumerate(model.names.values()):
            frame = tk.Frame(self.stats_frame)
            frame.pack(anchor=tk.W)
            
            color_square = tk.Canvas(frame, width=20, height=20, bg='#%02x%02x%02x' % colors[i])
            color_square.pack(side=tk.LEFT, padx=5)
            
            label = tk.Label(frame, text=f"{class_name}: 0")
            label.pack(side=tk.LEFT)
            self.labels[i] = label
            self.class_counts[i] = 0
        
        # 视频捕获对象
        self.cap = None
        self.running = False
        self.is_video_file = False
    
    def start_detection(self):
        """开始视频检测"""
        if self.is_video_file:
            self.cap = cv2.VideoCapture(self.video_file_path)
        else:
            self.cap = cv2.VideoCapture(0)
            
        if not self.cap.isOpened():
            print("无法打开摄像头或视频文件")
            return
            
        self.running = True
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.update_frame()
    
    def stop_detection(self):
        """停止视频检测"""
        self.running = False
        if self.cap:
            self.cap.release()
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
    
    def select_video(self):
        """选择视频文件"""
        self.video_file_path = filedialog.askopenfilename()
        if self.video_file_path:
            self.is_video_file = True
            print(f"已选择视频文件: {self.video_file_path}")
    
    def update_frame(self):
        """更新视频帧"""
        if self.running and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # 进行目标检测
                results = model(frame)
                
                # 重置计数器
                for class_id in self.class_counts:
                    self.class_counts[class_id] = 0
                
                # 绘制检测结果
                annotated_frame = results[0].plot()
                
                # 更新计数并绘制在图像上
                boxes = results[0].boxes
                for box in boxes:
                    cls = int(box.cls)
                    self.class_counts[cls] += 1
                    self.labels[cls].config(text=f"{results.names[cls]}: {self.class_counts[cls]}")
                
                # 将OpenCV图像转换为Tkinter兼容格式
                cv2image = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(cv2image)
                img = img.resize((640, 480))
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
            
            self.root.after(10, self.update_frame)
    
    def __del__(self):
        """清理资源"""
        if self.cap:
            self.cap.release()

if __name__ == "__main__":
    root = tk.Tk()
    app = SeaRescueDetectionSystem(root)
    root.mainloop()
```


