import cv2

url = "http://100.120.247.46:8080/video"
cap = cv2.VideoCapture(url)

if not cap.isOpened():
    print("ОШИБКА: Не удалось подключиться к потоку.")
else:
    print("УСПЕХ! Поток подключен.")
    ok, frame = cap.read()
    if ok:
        print(f"Размер кадра: {frame.shape}")
        cv2.imshow("Test Tablet Cam", frame)
        cv2.waitKey(3000) # Покажет окно на 3 секунды
    cap.release()
    cv2.destroyAllWindows()