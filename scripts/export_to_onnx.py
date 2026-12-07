import torch
import torchreid

# 1. Загрузка модели (та же, что и в reid.py)
model = torchreid.models.build_model(
    name='osnet_x0_25',
    num_classes=1000, # Для инференса это число не важно
    pretrained=True
)
model.eval()

# 2. Создаем "пустышку" для входа (стандартный размер для OSNet: 256x128)
dummy_input = torch.randn(1, 3, 256, 128)

# 3. Экспорт в ONNX
torch.onnx.export(
    model,
    dummy_input,
    "models/osnet_x0_25.onnx", # Сохраняем в папку models
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}},
    opset_version=11,
    dynamo=False
)
print("Модель успешно экспортирована в models/osnet_x0_25.onnx")