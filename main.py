import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
from sklearn.metrics import classification_report
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

class BagDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['Image']
        img_path = os.path.join(self.img_dir, img_name)
        
        if not os.path.exists(img_path):
            image = Image.new('RGB', (224, 224)) 
        else:
            image = Image.open(img_path).convert('RGB')
        
        if row['Backpack'] == 1:
            label = 2
        elif row['HandBag'] == 1 or row['ShoulderBag'] == 1:
            label = 1
        else:
            label = 0
            
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor(label, dtype=torch.long)

data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
}

def process_and_draw(img_path, model, device, detector):
    CLASS_LABELS = {0: "No Bag", 1: "Small Bag", 2: "Big Bag"}
    COLORS = {0: (0, 0, 255), 1: (0, 255, 255), 2: (0, 255, 0)}
    
    img = cv2.imread(img_path)
    if img is None:
        return None
        
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = detector(img_rgb, classes=[0], conf=0.25, verbose=False)
    
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            person_crop = img_rgb[y1:y2, x1:x2]
            
            if person_crop.shape[0] < 30 or person_crop.shape[1] < 30:
                continue
                
            pil_image = Image.fromarray(person_crop)
            input_tensor = data_transforms['val'](pil_image).unsqueeze(0).to(device)
            
            model.eval()
            with torch.no_grad():
                outputs = model(input_tensor)
                _, preds = torch.max(outputs, 1)
                predicted_class = preds.item()
                
            label_text = CLASS_LABELS[predicted_class]
            color = COLORS[predicted_class]
            
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_COMPLEX, 0.7, 2)

            text_y = max(y1, th + 5)

            cv2.rectangle(img, (x1, text_y - th - 5), (x1 + tw, text_y + 5), color, -1)
            cv2.putText(img, label_text, (x1, text_y), cv2.FONT_HERSHEY_COMPLEX, 0.7, (0,0,0), 2)
            
    return img

if __name__ == '__main__':
    img_folder = 'data'
    
    train_dataset = BagDataset('train.csv', img_folder, transform=data_transforms['train'])
    val_dataset = BagDataset('val.csv', img_folder, transform=data_transforms['val'])
    test_dataset = BagDataset('test.csv', img_folder, transform=data_transforms['val'])

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(model.fc.in_features, 3)
    )
    model = model.to(device)

    class_weights = torch.tensor([0.62, 1.05, 2.19]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)

    scaler = torch.amp.GradScaler('cuda')

    epochs = 10
    print("Начинаем обучение...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
        print(f"Эпоха {epoch+1}/{epochs}, Loss (Train): {running_loss/len(train_loader):.4f}")

    torch.save(model.state_dict(), 'bag_classifier.pth')

    print("\n--- ОЦЕНКА МЕТРИК НА ТЕСТОВОЙ ВЫБОРКЕ ---")
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    target_names = ['Без сумки', 'С небольшой сумкой', 'С большой сумкой']
    print(classification_report(all_labels, all_preds, target_names=target_names))

    detector = YOLO('yolov8n.pt')
    test_df = pd.read_csv('test.csv')
    sample_images = test_df['Image'].sample(3).tolist()

    plt.figure(figsize=(15, 5))
    for i, img_name in enumerate(sample_images):
        full_path = os.path.join(img_folder, img_name)
        result_img = process_and_draw(full_path, model, device, detector)
        
        if result_img is not None:
            cv2.imwrite(f"result_{img_name}", result_img)
            plt.subplot(1, 3, i+1)
            plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
            plt.title(img_name)
            plt.axis('off')

    plt.tight_layout()
    plt.show()
    print("Готово! Итоговые изображения сохранены.")