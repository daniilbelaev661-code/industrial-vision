import numpy as np
import onnxruntime as ort

# Загружаем модель
session = ort.InferenceSession("models/osnet_x0_25.onnx", providers=["CPUExecutionProvider"])

# Создаем тестовый "батч" из 1 картинки (размер 256x128)
dummy_input = np.random.randn(1, 3, 256, 128).astype(np.float32)

# Получаем имя входного тензора
input_name = session.get_inputs()[0].name

# Запускаем
outputs = session.run(None, {input_name: dummy_input})

print("Форма выходного тензора (эмбеддинга):", outputs[0].shape)
# Должно вывести: (1, 512) для osnet_x0_25