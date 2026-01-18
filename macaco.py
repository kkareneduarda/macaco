import cv2
import mediapipe as mp

base = cv2.imread('serio.jpeg')
pensando = cv2.imread('pensando.jpg')
sorrindo = cv2.imread('sorrindo.jpeg')

if base is None or pensando is None or sorrindo is None:
    print("Erro ao carregar as imagens")
    exit()

current_image = base.copy()

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.6)

def contar_dedos(hand_landmarks):
    dedos = 0

    tips = [4, 8, 12, 16, 20]
    if hand_landmarks.landmark[tips[0]].x < hand_landmarks.landmark[tips[0] - 1].x:
        dedos += 1  

    for tip in tips[1:]:
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            dedos += 1

    return dedos


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    dedos = -1  

    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            dedos = contar_dedos(handLms)

    if dedos == 2:
        current_image = sorrindo.copy()
    elif dedos == 1:
        current_image = pensando.copy()
    else:
        current_image = base.copy()

    
    img_resized = cv2.resize(current_image, (300, 300))
    frame[0:300, 0:300] = img_resized

    cv2.imshow("Camera", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
