"""Cấu hình toàn cục cho tác phẩm ASCII Christmas Tree.

Tách toàn bộ hằng số hình học, bảng màu, timeline và tham số camera vào đây
để dễ tinh chỉnh bố cục/ánh sáng mà không phải sửa logic tính toán hay render.
"""

import numpy as np

# Thông tin cửa sổ và lưới ký tự ASCII (tỉ lệ dọc 99x86, kích thước 792x1032 px)
TITLE = "ASCII Christmas Tree"
SIGN_TEXT = "ASCII CHRISTMAS · 2026"
HINT = "Space pause · R restart · S screenshot · Esc quit"
MONO = "consolas,menlo,dejavusansmono,couriernew,monospace"

CW, CH, FONT_PX = 8, 12, 13
COLS, ROWS = 99, 86
W, H = COLS * CW, ROWS * CH

# Dòng chữ chúc mừng hiển thị phía dưới cây ở giai đoạn cuối
MESSAGE = "M E R R Y   C H R I S T M A S"
MESSAGE_PX = 16

TAU = np.pi * 2.0
GOLDEN = np.pi * (3.0 - np.sqrt(5.0))
LOOP = 22.0                                     # Thời lượng một chu kỳ đầy đủ (giây)

# Timeline các giai đoạn diễn hoạt (giây)
T_GROW = (0.3, 4.2)                             # Thân và 7 tầng tán thông mọc từ gốc lên ngọn
T_GIFTS = (3.6, 4.8)                            # 5 hộp quà bật ra quanh gốc cây
T_GARLAND = (4.4, 5.8)                          # Dây kim tuyến vàng quấn dọc tán lá
T_BAUBLES = (5.2, 6.4)                          # Quả châu 3D xuất hiện trên đầu cành
T_LIGHTS = (6.0, 7.6)                           # 170 bóng đèn quét sáng từ gốc lên đỉnh
T_STAR = 7.6                                    # Ngôi sao đỉnh bừng sáng và tung tia lửa
T_SPIN = 4.6                                    # Bắt đầu xoay bàn xoay 3D mượt mà
T_MSG = 13.0                                    # Gõ dòng chữ MERRY CHRISTMAS
FLASH = 0.65                                    # Thời gian lóe trắng khi vật thể mới xuất hiện

SPIN_SPEED = 0.42                               # Tốc độ xoay bàn xoay (rad/s)
START_YAW = np.radians(18.0)                    # Góc nhìn mở đầu hơi lệch cho có chiều sâu 3D

# Thông số không gian cây thông (hệ tọa độ thế giới, y hướng lên)
FLOOR_Y = -0.90
TRUNK_TOP_Y = -0.54
TREE_BOT_Y = -0.64
TREE_TOP_Y = 0.90
TREE_BASE_R = 0.74
STAR_Y = 1.01                                   # Tâm ngôi sao 5 cánh trên đỉnh
N_TIERS = 7                                     # Số tầng tán thông phân lớp
N_LIGHTS = 170                                  # Tổng số bóng đèn nháy trên cây
N_BAUBLES = 28                                  # Tổng số quả châu 3D

# Mã phân vùng (part ID) phục vụ thuật toán dò biên 8 láng giềng
# Dùng chung một mã cho toàn bộ tán lá để chỉ kẻ viền bóng ngoài tán thông, tránh tạo vạch ngang cắt giữa cây
PART_TRUNK = 1
PART_FOLIAGE = 2
PART_GARLAND = 12
PART_STAR = 15
PART_BAUBLE_BASE = 20                           # 20..47: mỗi quả châu có ID riêng để lên viền tròn
PART_GIFT_BASE = 60                             # 60..64: mỗi hộp quà có ID riêng để lên cạnh hộp
PART_LIGHT = 90

# Bảng ký tự theo 4 mức sáng (tối -> sáng) và ký tự nét theo hướng tiếp tuyến
POOLS = ["1il!;:", "rtfjcvxz=+", "aeoun0{}[]<>", "08B$#&%Q"]
C = lambda ch: ord(ch) - 32
FILL = np.array([[C(p[k % len(p)]) for k in range(12)] for p in POOLS], dtype=np.int32)
SLOPE = np.array([C(c) for c in "-/|\\-"], dtype=np.int32)

# Bảng màu RGB (0..1 cho tính toán ánh sáng, 0..255 cho HUD)
WHITE = np.array([1.00, 0.98, 0.94], dtype=np.float32)
PINE_DARK = np.array([0.05, 0.34, 0.14], dtype=np.float32)
PINE_MID = np.array([0.11, 0.62, 0.24], dtype=np.float32)
PINE_TIP = np.array([0.24, 0.82, 0.36], dtype=np.float32)
FROST_TIP = np.array([0.74, 0.90, 0.84], dtype=np.float32)
TRUNK_COL = np.array([0.46, 0.27, 0.14], dtype=np.float32)
GOLD = np.array([1.00, 0.82, 0.24], dtype=np.float32)
GOLD_BRIGHT = np.array([1.00, 0.94, 0.56], dtype=np.float32)
WARM_GLOW = np.array([1.00, 0.72, 0.24], dtype=np.float32)

# Màu quả châu 3D (đỏ thẫm, vàng kim, xanh dương, hồng ruby, xanh ngọc)
BAUBLE_PALETTE = np.array([
    [0.98, 0.16, 0.22],
    [1.00, 0.78, 0.18],
    [0.24, 0.64, 1.00],
    [1.00, 0.30, 0.62],
    [0.22, 0.92, 0.76],
], dtype=np.float32)

# Màu bóng đèn dây: thiên về vàng ấm đặc trưng Giáng sinh, điểm xuyết đỏ, xanh, trắng ấm
LIGHT_PALETTE = np.array([
    [1.00, 0.84, 0.32],                         # Vàng ấm (chiếm tỉ lệ cao)
    [1.00, 0.72, 0.20],                         # Hổ phách
    [1.00, 0.22, 0.24],                         # Đỏ ruby
    [0.36, 0.82, 1.00],                         # Xanh băng
    [0.45, 1.00, 0.50],                         # Xanh ngọc
    [1.00, 0.96, 0.82],                         # Trắng ấm
], dtype=np.float32)

# Màu tuyết và bầu trời sao nền
SNOW_COL = np.array([0.86, 0.92, 1.00], dtype=np.float32)
STAR_BG_COL = np.array([
    [1.00, 1.00, 1.00],
    [0.74, 0.86, 1.00],
    [1.00, 0.88, 0.64],
], dtype=np.float32)

# Màu dòng chữ chúc mừng và HUD
MSG_GOLD = np.array([1.00, 0.84, 0.34], dtype=np.float32)
MSG_RED = np.array([1.00, 0.26, 0.32], dtype=np.float32)
HUD_DIM = (112, 118, 134)
HUD_ACCENT = (255, 210, 96)
HUD_SIGN = (188, 198, 216)

# Thông số hiệu ứng hậu kỳ và camera
TRAIL = 0.42                                    # Hệ số lưu vệt mờ của đối tượng chuyển động
EYE_POS = np.array([0.0, 0.14, 4.95], dtype=np.float32)
TARGET = np.array([0.0, -0.08, 0.0], dtype=np.float32)
ZOOM = 3.70

# Định nghĩa 5 hộp quà nhô rõ quanh chân cây: (x, z, width, height, depth, yaw_deg, box_rgb, ribbon_rgb)
GIFT_SPECS = [
    # Hộp đỏ nơ trắng nổi bật ở chính diện thấp dưới chân cây
    (0.00, 0.74, 0.27, 0.25, 0.23, 8.0, (0.98, 0.16, 0.20), (0.98, 0.98, 1.00)),
    # Hộp đỏ cam nơ vàng nổi bật ở bên trái chân cây
    (-0.72, 0.28, 0.27, 0.23, 0.25, -24.0, (0.96, 0.20, 0.16), (1.00, 0.84, 0.24)),
    # Hộp xanh lục nơ đỏ ở bên phải trước
    (0.68, 0.30, 0.26, 0.22, 0.24, 26.0, (0.14, 0.76, 0.36), (1.00, 0.22, 0.26)),
    # Hộp bạc trắng nơ đỏ ở phía phải sau
    (0.72, -0.36, 0.25, 0.26, 0.23, -18.0, (0.90, 0.93, 1.00), (0.98, 0.18, 0.24)),
    # Hộp vàng đồng nơ đỏ ở phía trái sau
    (-0.62, -0.46, 0.28, 0.22, 0.24, 34.0, (0.98, 0.70, 0.18), (0.96, 0.18, 0.24)),
]
