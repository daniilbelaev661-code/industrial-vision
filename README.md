# Industrial Vision

Учебный прототип системы промышленного компьютерного зрения. Приложение получает видеопоток из файла, USB-камеры или RTSP-источника, выполняет детекцию объектов и трекинг, анализирует СИЗ, дым/огонь и разливы, а также формирует события и сохраняет evidence.

В проекте предусмотрены два сценария запуска:

1. **Обычный компьютер Windows/Linux** — для разработки, проверки GUI и ONNX-моделей.
2. **Lichee Pi 4A (TH1520, RISC-V64, RevyOS)** — отдельный профиль зависимостей и ONNX Runtime для платы.

> Важно: успешный запуск на ПК не подтверждает работу NPU на Lichee Pi 4A. Наличие NPU-провайдера, совместимость операторов моделей и реальную производительность можно окончательно проверить только на самой плате.

## 1. Что находится в проекте

- `scripts/gui_app.py` — основное GUI-приложение.
- `src/inference/detector.py` — запуск ONNX-моделей через ONNX Runtime.
- `src/tracking/tracker.py` — сопоставление обнаруженных объектов и поддержание ID.
- `configs/configuration.yaml` — пути к моделям, пороги детекции, параметры камер и событий.
- `models/` — ONNX-модели, необходимые GUI.
- `scripts/test_lichee_models.py` — проверка загрузки и выполнения всех четырёх моделей на тестовом кадре.
- `scripts/check_lichee_runtime.py` — диагностика окружения Lichee.
- `scripts/install_lichee.sh` — установка зависимостей на Lichee Pi 4A с RevyOS.
- `Dockerfile.lichee`, `docker-compose.lichee.yml` — контейнерный профиль для платы.
- `docker-compose.hhb.yml` — окружение HHB toolchain на x86-64 компьютере.

## 2. Запуск на Windows 10/11

### Требования

- Windows 10 или Windows 11 x64.
- Python 3.11 x64 (рекомендуемая версия для повторяемого окружения).
- Драйверы USB-камеры, если используется камера.
- Достаточно места на диске для виртуального окружения и зависимостей.

### Шаг 1. Распаковать проект

Например, в каталог:

```text
C:\IndustrialVision\
```

Откройте PowerShell в корне распакованного проекта — там, где находятся `README.md`, `requirements.txt` и папка `scripts`.

### Шаг 2. Создать виртуальное окружение

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Если PowerShell запрещает запуск скрипта активации, разрешите его только для текущего окна:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Проверьте версию Python:

```powershell
python --version
```

### Шаг 3. Установить зависимости

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

В `requirements.txt` также указаны Torch и TorchVision для необязательного Re-ID. На обычном ПК они могут устанавливаться довольно долго и занимать много места. Для основного ONNX GUI и запуска детекторов эти библиотеки не обязательны: Re-ID в конфигурации по умолчанию выключен (`reid.enabled: false`). Если установка Torch/TorchVision завершилась ошибкой, сначала можно установить остальные зависимости отдельно:

```powershell
python -m pip install "opencv-python>=4.8,<5" "numpy>=1.26,<3" "PyYAML>=6.0" "Pillow>=10,<13" "customtkinter>=5.2,<6" "onnxruntime>=1.17,<2" "fastapi>=0.115,<1" "uvicorn[standard]>=0.31,<1" "pydantic>=2.9,<3" "python-multipart>=0.0.12" "python-dotenv>=1.0"
```

### Шаг 4. Проверить ONNX Runtime

```powershell
python -c "import onnxruntime as ort; print('ONNX Runtime:', ort.__version__); print('Providers:', ort.get_available_providers())"
```

Для обычного запуска достаточно `CPUExecutionProvider`. Если установлен совместимый `onnxruntime-gpu` и CUDA/cuDNN, может быть доступен CUDA provider, но его установка не требуется для проверки проекта.

### Шаг 5. Проверить все модели до запуска GUI

```powershell
python scripts/test_lichee_models.py
```

Скрипт загружает модели, указанные в `configs/configuration.yaml`, и выполняет пробный инференс на искусственном пустом кадре. Ожидается `[OK]` для четырёх ключей:

- `person_tracker` — `models/yolov8n.onnx`;
- `ppe_detector` — `models/ppe_v2.onnx`;
- `smoke_fire_detector` — `models/smoke_fire_detector.onnx`;
- `spill_detector` — `models/spill_detector.onnx`.

Если тест завершился с `[FAIL]`, сохраните полный текст ошибки: GUI до устранения проблемы может не запуститься.

### Шаг 6. Запустить GUI

```powershell
python scripts/gui_app.py
```

В окне приложения выберите источник видео:

- **Файл** — путь к локальному видео;
- **Камера** — индекс камеры, обычно `0` для первой USB-камеры;
- **RTSP** — адрес RTSP-потока.

Видео и датасеты в архив не включены. Для проверки через файл используйте собственный видеофайл. Модели должны находиться в `models/` с именами, указанными в конфигурации.

## 3. Запуск на Linux x86-64

Установите Python 3.11, `python3-venv`, `python3-tk`, OpenCV-зависимости и инструменты сборки, если они нужны вашей системе. Затем из корня проекта:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/test_lichee_models.py
python scripts/gui_app.py
```

Для GUI должна быть доступна графическая сессия. При запуске через SSH настройте X11 forwarding либо используйте локальный терминал рабочего стола.

## 4. Запуск на Lichee Pi 4A / TH1520

### Требования к плате

- Lichee Pi 4A с архитектурой RISC-V 64-bit (`riscv64`).
- RevyOS-образ с поддержкой TH1520 NPU и Python 3.11.
- Графическая сессия X11 для отображения GUI.
- Подключённая камера или доступный видеофайл/RTSP-источник.
- Для NPU — совместимые драйвер TH1520, SHL-библиотеки и пакет `hhb_onnxruntime_th1520`.

Профиль установки в этом проекте рассчитан на CPython 3.11 и загружает wheel `hhb_onnxruntime_th1520` версии 2.6.0 для `linux_riscv64`. Если версия Python или ABI на установленном образе отличаются, установщик остановится или wheel не установится. Не заменяйте пакет случайным wheel для другой архитектуры.

### Шаг 1. Перенести и распаковать проект

Перенесите архив на плату (например, через USB или `scp`), затем:

```bash
unzip industrial_vision_lichee_ready.zip
cd in_zip
```

Если имя каталога после распаковки отличается, перейдите в каталог, где находятся `README.md`, `scripts/` и `models/`.

### Шаг 2. Проверить платформу

```bash
uname -m
cat /etc/os-release
python3 --version
```

Ожидается архитектура `riscv64` и Python `3.11`. Если архитектура или версия Python отличаются, не запускайте установщик вслепую: сначала требуется подходящий runtime wheel и согласованный образ ОС.

### Шаг 3. Установить зависимости и runtime

Из корня проекта:

```bash
chmod +x scripts/install_lichee.sh run_lichee.sh
./scripts/install_lichee.sh
```

Установщик проверяет `riscv64` и Python 3.11, устанавливает системные библиотеки, Python-зависимости, SHL и wheel `hhb_onnxruntime_th1520`. Для установки пакетов использует `sudo`, поэтому потребуется пароль пользователя.

Установщик скачивает wheel из внешнего GitHub release. Для этого на плате нужен доступ в интернет. Если загрузка или установка wheel не удалась, сохраните вывод терминала — это означает, что NPU runtime ещё не установлен корректно.

### Шаг 4. Проверить окружение и модели

```bash
python3 scripts/check_lichee_runtime.py
python3 scripts/test_lichee_models.py
```

В диагностике проверьте:

- архитектура определяется как `riscv64`;
- Python-модули `cv2`, `numpy`, `yaml`, `PIL`, `customtkinter`, `onnxruntime` импортируются;
- все четыре ONNX-файла найдены;
- в ONNX Runtime отображается доступный аппаратный provider TH1520/SHL, если он поддержан установленной сборкой.

Тест моделей должен завершиться без `[FAIL]`. Сам факт присутствия NPU provider ещё не доказывает, что все операции модели исполняются на NPU: часть графа может выполняться на CPU. Это необходимо подтвердить по runtime-логам/профилированию на плате.

### Шаг 5. Запустить GUI

```bash
./run_lichee.sh
```

Скрипт сначала выполняет проверку окружения, затем запускает `scripts/gui_app.py`.

Если запуск идёт из SSH, проверьте наличие графического дисплея:

```bash
echo "$DISPLAY"
```

При пустом `DISPLAY` GUI не сможет открыть окно. Используйте терминал графической сессии платы или корректно настройте X11 forwarding.

### Выбор ONNX Runtime provider

По умолчанию используется `IV_ORT_PROVIDER=auto`: приложение ищет известные TH1520/SHL providers, затем добавляет CPU fallback. Количество потоков CPU задаётся переменной `IV_ORT_THREADS` (по умолчанию `4`). Например:

```bash
IV_ORT_PROVIDER=auto IV_ORT_THREADS=4 ./run_lichee.sh
```

Принудительно указывать имя provider можно только если оно действительно присутствует в выводе `onnxruntime.get_available_providers()`. Если доступен только `CPUExecutionProvider`, NPU-ускорение не активно.

## 5. Docker на Lichee Pi 4A

Docker-профиль предназначен для сборки и запуска **на самой плате**, чтобы образ имел архитектуру RISC-V64. Не собирайте этот Dockerfile как обычный Windows-контейнер и не переносите на плату x86-образ.

Установите Docker на RevyOS (названия пакетов могут зависеть от образа):

```bash
sudo apt update
sudo apt install -y docker.io docker-compose-plugin
sudo usermod -aG docker "$USER"
```

Выйдите из системы и войдите снова. Перейдите в корень проекта и выполните:

```bash
xhost +local:root
docker compose -f docker-compose.lichee.yml build
docker compose -f docker-compose.lichee.yml up
```

Контейнер использует `privileged: true` для доступа к устройствам хоста и монтирует X11 socket. NPU kernel driver должен быть установлен и загружен **на хостовой RevyOS** — Docker сам по себе драйвер не устанавливает. Если окно GUI не открывается в Docker, сначала проверьте native-запуск по разделу 4.

Для остановки контейнера нажмите `Ctrl+C`, затем при необходимости:

```bash
docker compose -f docker-compose.lichee.yml down
```

## 6. HHB: назначение и запуск среды инструментов

HHB (Heterogeneous Honey Badger) — инструментальная цепочка для подготовки/компиляции нейросетевых моделей под поддерживаемые ускорители T-Head. В данном проекте `docker-compose.hhb.yml` запускает отдельную среду HHB на x86-64 компьютере:

```bash
docker compose -f docker-compose.hhb.yml run --rm hhb bash
hhb --version
```

Эта команда только открывает окружение HHB. Она **не конвертирует автоматически** четыре модели из `models/` и не меняет backend GUI. Для каждой модели нужно отдельно проверить совместимость архитектуры, ONNX opset, входов/выходов и поддерживаемых операторов, затем выполнить конвертацию по командам, соответствующим конкретной версии HHB и модели.

В текущем проекте GUI загружает ONNX через ONNX Runtime. Поэтому наличие HHB в Docker на ПК само по себе не означает, что GUI на плате использует NPU. Для NPU необходим совместимый runtime provider и модельный граф, поддерживаемый этим provider. Если конкретная модель не поддерживается NPU, возможен CPU fallback; это может снизить скорость.

## 7. Полезные диагностические команды

### Windows PowerShell

```powershell
python --version
python -c "import onnxruntime as ort; print(ort.__version__); print(ort.get_available_providers())"
python scripts/test_lichee_models.py
```

### Lichee Pi 4A

```bash
uname -m
python3 --version
python3 -c 'import onnxruntime as ort; print(ort.__version__); print(ort.get_available_providers())'
python3 scripts/check_lichee_runtime.py
python3 scripts/test_lichee_models.py
```

## 8. Частые проблемы

**`ONNX model not found`**

Запускайте команды из корня проекта. Проверьте наличие файлов `models/yolov8n.onnx`, `models/ppe_v2.onnx`, `models/smoke_fire_detector.onnx`, `models/spill_detector.onnx` и соответствующие пути в `configs/configuration.yaml`.

**`No module named ...`**

Убедитесь, что активировано нужное виртуальное окружение на ПК, либо повторите установку зависимостей для соответствующей платформы. На Lichee используйте `scripts/install_lichee.sh`, а не обычный `requirements.txt` с Torch/TorchVision.

**На Lichee доступен только `CPUExecutionProvider`**

NPU provider не активен или его библиотека/драйвер не обнаружены. Проверьте RevyOS image, драйвер TH1520, SHL libraries и установленный wheel `hhb_onnxruntime_th1520`. Не считайте CPU fallback аппаратным ускорением.

**`ImportError` при загрузке ONNX Runtime или SHL**

Проверьте, что wheel соответствует `riscv64` и CPython 3.11, а системные SHL-библиотеки доступны загрузчику динамических библиотек (`ldconfig`).

**GUI не открывается**

Проверьте графическую сессию и переменную `DISPLAY`. Для первого запуска на плате предпочтителен запуск из локального desktop terminal, а не из Docker/SSH.

**Камера не открывается**

Проверьте индекс камеры, права пользователя на `/dev/video*`, подключение камеры и поддержку её формата OpenCV. Для отделения проблемы камеры от проблемы GUI сначала попробуйте локальный видеофайл.

## 9. Ограничения проверки

- Видео и датасеты не входят в архив; для проверки видеопотока предоставьте собственный источник.
- Проверка моделей на пустом тестовом кадре подтверждает загрузку и выполнение графа, но не качество детекции. Для оценки качества нужны размеченные изображения/видео.
- Запуск на Windows подтверждает работу desktop-окружения, но не совместимость с RISC-V и не работу NPU.
- Реальную поддержку всех операторов ONNX-моделей, работу TH1520 NPU, FPS, температуру и длительную стабильность можно подтвердить только на физической Lichee Pi 4A.
