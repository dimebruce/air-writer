import sys
import ctypes
import numpy as np
import cv2
import mediapipe as mp

from PyQt6.QtCore import Qt, QTimer, QRect
from PyQt6.QtGui import QImage, QPainter, QFont
from PyQt6.QtWidgets import QApplication, QWidget


# ========= CONFIG =========
CAM_INDEX = 0

# Pinch (índice+pulgar) para dibujar
PINCH_RATIO = 0.35     # más bajo = más "juntos" deben estar (0.25-0.45 típico)

# Suavizado del cursor (EMA)
ALPHA = 0.65           # 0..1  (más alto = sigue más rápido; más bajo = más estable)

# Trazo continuo (anti gaps)
SUBDIV = 10            # cuántos segmentos interpolar entre puntos (más = más continuo)
MAX_JUMP_PX = 220      # si hay salto enorme (pérdida tracking), corta el trazo

# Estilo neón
BRUSH_COLOR = (255, 210, 100)   # RGB
BRUSH_W_CORE = 4
BRUSH_W_GLOW = 18

# Preview (PiP)
PIP_W = 520
PIP_MARGIN = 18
PIP_OPACITY = 0.9
DRAW_HAND_LANDMARKS_ON_PIP = True

FPS = 60
# =========================


# --- Windows click-through + global hotkeys helpers ---
user32 = ctypes.windll.user32

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080

WM_HOTKEY = 0x0312
MOD_NOREPEAT = 0x4000

VK_ESCAPE = 0x1B
VK_C = ord('C')

HOTKEY_ID_CLEAR = 1
HOTKEY_ID_EXIT = 2


def make_window_click_through(hwnd: int):
    ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    ex_style |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW
    user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex_style)


def register_hotkeys(hwnd: int):
    # OJO: hotkeys globales pueden fallar si otra app ya los tomó.
    user32.RegisterHotKey(hwnd, HOTKEY_ID_CLEAR, MOD_NOREPEAT, VK_C)
    user32.RegisterHotKey(hwnd, HOTKEY_ID_EXIT, MOD_NOREPEAT, VK_ESCAPE)


def unregister_hotkeys(hwnd: int):
    try:
        user32.UnregisterHotKey(hwnd, HOTKEY_ID_CLEAR)
        user32.UnregisterHotKey(hwnd, HOTKEY_ID_EXIT)
    except Exception:
        pass


class Overlay(QWidget):
    def __init__(self):
        super().__init__()

        # Ventana sin bordes, siempre arriba, transparente
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)

        # Pantalla completa
        screen = QApplication.primaryScreen().geometry()
        self.screen_rect = screen
        self.setGeometry(screen)

        # Canvas RGBA
        self.canvas = np.zeros((screen.height(), screen.width(), 4), dtype=np.uint8)

        # MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

        # Cámara
        self.cap = cv2.VideoCapture(CAM_INDEX)
        if not self.cap.isOpened():
            raise RuntimeError("No pude abrir la webcam. Prueba CAM_INDEX=1")

        # Intentar subir FPS (no siempre lo respeta)
        try:
            self.cap.set(cv2.CAP_PROP_FPS, FPS)
        except Exception:
            pass

        self.last_frame_bgr = None
        self.last_hand_landmarks = None

        self.pen_down = False

        # Suavizado (float)
        self.sx = None
        self.sy = None
        self.prev = None

        # Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.tick)
        self.timer.start(int(1000 / FPS))

        self._click_through_applied = False
        self._hotkeys_applied = False

    def showEvent(self, event):
        super().showEvent(event)
        hwnd = int(self.winId())

        if not self._click_through_applied:
            make_window_click_through(hwnd)
            self._click_through_applied = True

        if not self._hotkeys_applied:
            register_hotkeys(hwnd)
            self._hotkeys_applied = True

    def closeEvent(self, event):
        hwnd = int(self.winId())
        unregister_hotkeys(hwnd)

        try:
            self.cap.release()
        except Exception:
            pass
        event.accept()

    # Hotkeys globales (C / ESC) llegan por WM_HOTKEY aquí:
    def nativeEvent(self, eventType, message):
        try:
            msg = ctypes.wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY:
                hotkey_id = msg.wParam
                if hotkey_id == HOTKEY_ID_CLEAR:
                    self.canvas[:] = 0
                    self.prev = None
                    self.update()
                    return True, 0
                if hotkey_id == HOTKEY_ID_EXIT:
                    self.close()
                    return True, 0
        except Exception:
            pass
        return super().nativeEvent(eventType, message)

    # Fallback (si por algo el hotkey falla)
    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape:
            self.close()
        elif e.key() == Qt.Key.Key_C:
            self.canvas[:] = 0
            self.prev = None
            self.update()

    def tick(self):
        ok, frame = self.cap.read()
        if not ok:
            return

        frame = cv2.flip(frame, 1)
        self.last_frame_bgr = frame

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        self.last_hand_landmarks = None
        if not res.multi_hand_landmarks:
            self.pen_down = False
            self.prev = None
            self.update()
            return

        hand_lms = res.multi_hand_landmarks[0]
        self.last_hand_landmarks = hand_lms
        lm = hand_lms.landmark

        # Puntos clave
        idx = lm[8]    # index tip
        thb = lm[4]    # thumb tip
        wrist = lm[0]
        mcp = lm[9]    # middle mcp (tamaño mano aprox)

        # Pinch robusto: distancia índice-pulgar / tamaño mano
        pinch_dist = ((idx.x - thb.x)**2 + (idx.y - thb.y)**2) ** 0.5
        hand_scale = ((wrist.x - mcp.x)**2 + (wrist.y - mcp.y)**2) ** 0.5 + 1e-6
        pinch_ratio = pinch_dist / hand_scale

        self.pen_down = pinch_ratio < PINCH_RATIO

        # Mapear a pantalla
        H, W = self.canvas.shape[0], self.canvas.shape[1]
        x = idx.x * W
        y = idx.y * H

        # Suavizado EMA en float
        if self.sx is None:
            self.sx, self.sy = x, y
        else:
            self.sx = (1 - ALPHA) * self.sx + ALPHA * x
            self.sy = (1 - ALPHA) * self.sy + ALPHA * y

        curr = (float(self.sx), float(self.sy))

        if self.pen_down:
            if self.prev is not None:
                # si hay salto grande (tracking perdido), corta
                dx = curr[0] - self.prev[0]
                dy = curr[1] - self.prev[1]
                if (dx*dx + dy*dy) ** 0.5 > MAX_JUMP_PX:
                    self.prev = curr
                else:
                    self.draw_glow_line_continuous(self.prev, curr)
                    self.prev = curr
            else:
                self.prev = curr
        else:
            self.prev = None

        self.update()

    def draw_glow_line_continuous(self, p1, p2):
        # Interpola para evitar “punteado”
        x1, y1 = p1
        x2, y2 = p2

        # subdiv dinámico (según distancia)
        dist = max(abs(x2 - x1), abs(y2 - y1))
        steps = int(max(SUBDIV, dist / 12))  # más distancia = más subdiv
        steps = min(steps, 80)

        glow_color = (*BRUSH_COLOR, 40)
        core_color = (*BRUSH_COLOR, 230)

        last = (int(x1), int(y1))
        for i in range(1, steps + 1):
            t = i / steps
            xi = int(x1 + (x2 - x1) * t)
            yi = int(y1 + (y2 - y1) * t)
            curr = (xi, yi)

            cv2.line(self.canvas, last, curr, glow_color, BRUSH_W_GLOW, cv2.LINE_AA)
            cv2.line(self.canvas, last, curr, core_color, BRUSH_W_CORE, cv2.LINE_AA)
            last = curr

    def paintEvent(self, event):
        painter = QPainter(self)

        # PiP
        if self.last_frame_bgr is not None:
            pip_img = self.build_pip_image(self.last_frame_bgr, self.last_hand_landmarks)
            if pip_img is not None:
                x = PIP_MARGIN
                y = PIP_MARGIN
                painter.setOpacity(PIP_OPACITY)
                painter.drawImage(QRect(x, y, pip_img.width(), pip_img.height()), pip_img)
                painter.setOpacity(1.0)

                painter.setPen(Qt.GlobalColor.white)
                painter.setFont(QFont("Segoe UI", 12))
                msg = "✍️ Dibujando (pinch)" if self.pen_down else "👌 Pinch para dibujar | C=limpiar | ESC=salir (global)"
                painter.drawText(x + 14, y + pip_img.height() - 18, msg)

        # Canvas encima
        h, w, _ = self.canvas.shape
        img = QImage(self.canvas.data, w, h, QImage.Format.Format_RGBA8888)
        painter.drawImage(0, 0, img)

        painter.end()

    def build_pip_image(self, frame_bgr, hand_lms):
        pip = frame_bgr.copy()

        if DRAW_HAND_LANDMARKS_ON_PIP and hand_lms is not None:
            self.mp_draw.draw_landmarks(
                pip,
                hand_lms,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                self.mp_draw.DrawingSpec(color=(0, 200, 255), thickness=2),
            )

        h, w = pip.shape[:2]
        scale = PIP_W / w
        new_w = PIP_W
        new_h = int(h * scale)
        pip = cv2.resize(pip, (new_w, new_h), interpolation=cv2.INTER_AREA)

        pip_rgba = cv2.cvtColor(pip, cv2.COLOR_BGR2RGBA)
        qimg = QImage(pip_rgba.data, pip_rgba.shape[1], pip_rgba.shape[0], QImage.Format.Format_RGBA8888)
        return qimg.copy()


def main():
    import os
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    print(">> Arrancando overlay...")
    app = QApplication(sys.argv)
    try:
        w = Overlay()
        w.showFullScreen()
        print(">> Overlay mostrado. Hotkeys: C limpia, ESC sale.")
        sys.exit(app.exec())
    except Exception as e:
        print("!! CRASH:", repr(e))
        raise
    app = QApplication(sys.argv)
    w = Overlay()
    w.showFullScreen()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()