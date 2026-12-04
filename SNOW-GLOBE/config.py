"""Cấu hình toàn cục cho tác phẩm ASCII Snow Globe.

Tập trung toàn bộ hằng số không gian quả cầu, cabin gỗ mùa đông, bảng màu,
timeline diễn hoạt và thông số camera để dễ điều chỉnh bố cục & ánh sáng.
"""

import numpy as np

# Cửa sổ và lưới ký tự mịn 113x104 (791x1040 px) để ngôi nhà & tuyết hiện sắc nét
TITLE = "ASCII Snow Globe"
SIGN_TEXT = "ASCII SNOW GLOBE · 2026"
HINT = "Space pause · R restart · S screenshot · Esc quit"
MONO = "consolas,menlo,dejavusansmono,couriernew,monospace"

CW, CH, FONT_PX = 7, 10, 11
COLS, ROWS = 113, 104
W, H = COLS * CW, ROWS * CH

MESSAGE = "L E T   I T   S N O W"
MESSAGE_PX = 16

TAU = np.pi * 2.0
GOLDEN = np.pi * (3.0 - np.sqrt(5.0))
LOOP = 22.0                                     # Chu kỳ diễn hoạt (giây)

# Timeline các giai đoạn diễn hoạt (giây)
T_BUILD = (0.2, 4.2)                            # Dựng đế gỗ -> nền tuyết -> cabin & thông -> chụp vòm kính
T_GLASS = (3.4, 4.5)                            # Luồng sáng băng đóng kín vòm cầu thủy tinh
T_LIGHTS_ON = (4.2, 5.6)                        # Cửa sổ sáng vàng ấm, đèn hiên bật, kích hoạt tuyết xoáy
T_SPIN = 5.8                                    # Bắt đầu xoay bàn xoay 360 độ mượt mà
T_MSG = 10.8                                    # Gõ dòng chữ LET IT SNOW phía dưới chân đế
FLASH = 0.60

SPIN_SPEED = 0.36                               # Tốc độ xoay chậm êm dịu (rad/s)
START_YAW = 0.0                                 # Mở đầu hướng thẳng mặt tiền ngôi nhà ấm áp

# Hình học quả cầu tuyết và đế gỗ (căn chỉnh để chân đế dừng gọn trên dòng LET IT SNOW)
GLOBE_C = np.array([0.0, 0.30, 0.0], dtype=np.float32)
R_GLOBE = 0.84
SNOW_Y = -0.22                                  # Cao độ mặt tuyết trung bình trong lòng cầu
PED_TOP_Y = -0.32
PED_BOT_Y = -0.74
N_SNOWFLAKES = 320                              # Số bông tuyết 3D xoáy bên trong quả cầu

# Mã phân vùng (part ID) phục vụ kẻ viền ASCII sắc nét theo từng khối kiến trúc
PART_PEDESTAL = 1
PART_PLAQUE = 2
PART_SNOW = 3
PART_WALL = 4
PART_ROOF = 5
PART_CHIMNEY = 6
PART_DOOR = 7
PART_PINE_BASE = 10                             # 10..12 cho 3 cây thông phủ tuyết
PART_LIGHT = 20

# Ký tự lấp đầy 4 mức sáng và nét theo hướng
POOLS = ["1il!;:", "rtfjcvxz=+", "aeoun0{}[]<>", "08B$#&%Q"]
C = lambda ch: ord(ch) - 32
FILL = np.array([[C(p[k % len(p)]) for k in range(12)] for p in POOLS], dtype=np.int32)
SLOPE = np.array([C(c) for c in "-/|\\-"], dtype=np.int32)

# Bảng màu RGB (0..1 cho 3D, 0..255 cho HUD)
WHITE = np.array([1.00, 0.99, 1.00], dtype=np.float32)
ICE_BLUE = np.array([0.62, 0.84, 1.00], dtype=np.float32)
GLASS_RIM = np.array([0.74, 0.90, 1.00], dtype=np.float32)
GLASS_SPEC = np.array([0.92, 0.97, 1.00], dtype=np.float32)
SNOW_WHITE = np.array([0.90, 0.95, 1.00], dtype=np.float32)
SNOW_SHADOW = np.array([0.60, 0.72, 0.90], dtype=np.float32)

WOOD_DARK = np.array([0.38, 0.20, 0.10], dtype=np.float32)
WOOD_MID = np.array([0.56, 0.32, 0.16], dtype=np.float32)
BRASS = np.array([0.96, 0.76, 0.32], dtype=np.float32)
CABIN_WOOD = np.array([0.64, 0.38, 0.20], dtype=np.float32)
CABIN_LOG_DARK = np.array([0.42, 0.23, 0.11], dtype=np.float32)
STONE_CHIMNEY = np.array([0.52, 0.48, 0.54], dtype=np.float32)
DOOR_RED = np.array([0.78, 0.18, 0.18], dtype=np.float32)
WINDOW_WARM = np.array([1.00, 0.80, 0.30], dtype=np.float32)
WINDOW_HOT = np.array([1.00, 0.94, 0.62], dtype=np.float32)
WINDOW_FRAME = np.array([0.28, 0.16, 0.08], dtype=np.float32)
PINE_GREEN = np.array([0.10, 0.62, 0.26], dtype=np.float32)
PINE_DARK = np.array([0.05, 0.36, 0.16], dtype=np.float32)
SMOKE_COL = np.array([0.72, 0.78, 0.88], dtype=np.float32)

EAVE_LIGHT_COLORS = np.array([
    [1.00, 0.24, 0.26],                         # Đỏ
    [1.00, 0.82, 0.24],                         # Vàng ấm
    [0.24, 0.94, 0.44],                         # Xanh lá
    [0.34, 0.82, 1.00],                         # Xanh băng
    [1.00, 0.44, 0.78],                         # Hồng
], dtype=np.float32)

STAR_BG_COL = np.array([
    [1.00, 1.00, 1.00],
    [0.70, 0.84, 1.00],
    [1.00, 0.88, 0.68],
], dtype=np.float32)

# Màu chữ thông điệp và HUD tông lạnh mùa đông
MSG_ICE = np.array([0.70, 0.88, 1.00], dtype=np.float32)
MSG_WARM = np.array([1.00, 0.52, 0.38], dtype=np.float32)
HUD_DIM = (100, 110, 132)
HUD_ACCENT = (150, 210, 255)
HUD_SIGN = (170, 184, 210)

TRAIL = 0.40
EYE_POS = np.array([0.0, 0.22, 4.95], dtype=np.float32)
TARGET = np.array([0.0, -0.02, 0.0], dtype=np.float32)
ZOOM = 3.92
