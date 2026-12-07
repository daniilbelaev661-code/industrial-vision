# Запуск Industrial Vision на Lichee Pi 4A (TH1520 / RevyOS)

В этом профиле GUI использует ONNX Runtime напрямую. На Lichee Pi 4A ставится пакет `hhb_onnxruntime_th1520` (RISC-V, CPython 3.11), а ONNX Runtime выбирает доступный TH1520/SHL Execution Provider. Если NPU provider недоступен или конкретная операция не поддержана, ONNX Runtime использует CPU fallback.

## Что изменено в проекте

- Убрана обязательная зависимость GUI от Ultralytics и PyTorch для детекции.
- `Detector` выполняет ONNX через ONNX Runtime; поддерживает типичный выход YOLOv8 (`[1, 4+classes, candidates]`) и YOLOv5 COCO layout.
- `Tracker` больше не вызывает `YOLO.track()`. Детекция выполняется ONNX Runtime, ID сопоставляются лёгким class-aware IoU tracker.
- OSNet Re-ID стал опциональным и по умолчанию выключен. Без него приложение не импортирует Torch/TorchReID.
- PPE, Smoke/Fire и Spill используют тот же ONNX Runtime backend.
- Добавлены native installer и отдельный Dockerfile/Compose для Lichee Pi 4A.

## Требования

1. Lichee Pi 4A / TH1520 с RISC-V64.
2. RevyOS image с Python 3.11 и NPU driver. В Sipeed guide указано, что NPU-драйвер доступен в образах 20230920 или новее.
3. Графическая сессия X11, если запускается desktop GUI.
4. NPU runtime SHL + `hhb_onnxruntime_th1520` для NPU; CPU fallback остаётся доступен.

## Вариант A — установка напрямую на плату (рекомендуется для первого запуска)

Скопируйте проект на плату, откройте терминал в корне проекта и выполните:

```bash
chmod +x scripts/install_lichee.sh run_lichee.sh
./scripts/install_lichee.sh
```

Запуск:

```bash
./run_lichee.sh
```

Если приложение запущено из SSH, сначала подключите X11 forwarding или используйте desktop terminal на самой плате. Проверить дисплей:

```bash
echo "$DISPLAY"
```

## Вариант B — Docker на самой плате

Docker image необходимо собирать на Lichee Pi 4A, чтобы получить RISC-V64 образ. В корне проекта:

```bash
sudo apt update
sudo apt install -y docker.io docker-compose-plugin
sudo usermod -aG docker "$USER"
```

Выйдите из системы и войдите снова, затем:

```bash
xhost +local:root
docker compose -f docker-compose.lichee.yml build
docker compose -f docker-compose.lichee.yml up
```

В compose включён privileged mode, чтобы контейнер мог видеть устройства хоста. NPU kernel driver всё равно должен быть установлен и загружен на хостовой RevyOS. Если GUI не открывается, сначала проверьте native запуск из варианта A — это отделит проблему X11/Docker от проблемы inference.

## HHB: где он используется

HHB toolchain нужен на обычном x86-64 компьютере для подготовки/конвертации моделей под TH1520. Sipeed публикует контейнер `hhb4tools/hhb:2.4.5` и Xuantie cross-toolchain. Для него добавлен `docker-compose.hhb.yml`:

```bash
docker compose -f docker-compose.hhb.yml run --rm hhb bash
hhb --version
export PATH=/tools/Xuantie-900-gcc-linux-5.10.4-glibc-x86_64-V2.6.1-light.1/bin:$PATH
```

Важно: в Sipeed examples явно показаны YOLOv5 и другие конкретные архитектуры, но не гарантируется успешная конвертация произвольного YOLOv8 export. Поэтому проект не подменяет исходные модели автоматически неподтверждёнными бинарниками HHB. Сначала запускается ONNX Runtime backend; если NPU provider не принимает конкретную YOLOv8 модель, её надо отдельно проверить/адаптировать HHB-конвертацией и сравнить выходы.

## Проверка runtime

```bash
python3 scripts/check_lichee_runtime.py
python3 scripts/test_lichee_models.py
```

В списке ONNX Runtime providers должен присутствовать не только `CPUExecutionProvider`, но и provider для TH1520/SHL. Название зависит от сборки wheel. Второй скрипт пытается загрузить и выполнить все четыре GUI-модели на тестовом кадре. Окончательное подтверждение NPU требует успешного запуска модели и проверки логов/профилирования на плате.

Можно принудительно выбрать provider, если он отображается в `get_available_providers()`:

```bash
IV_ORT_PROVIDER=THeadExecutionProvider ./run_lichee.sh
```

Оставляйте `IV_ORT_PROVIDER=auto`, если точное имя provider отличается.

## Источник видео

В GUI можно указать:
- `0` или `1` для USB-камеры (тип источника «Камера»);
- путь к видеофайлу (тип «Файл»);
- RTSP URL (тип «RTSP»).

Видео и датасеты в архив не включены. Модели ONNX должны находиться в `models/` с именами из `configs/configuration.yaml`.

## Ограничения, которые нельзя проверить без платы

- Реальное наличие NPU driver и его совместимость с установленным RevyOS image.
- Доступность TH1520 provider из установленного wheel внутри конкретного образа.
- Поддержка всех операторов и всех четырёх ONNX-моделей NPU backend-ом.
- Работа Tk/X11 внутри Docker на конкретной конфигурации дисплея.
- FPS и точность после переноса.

При отсутствии NPU provider используйте CPU wheel `hhb_onnxruntime_c920` вместо TH1520 wheel. Наиболее надёжная первая проверка — native запуск и runtime preflight.
