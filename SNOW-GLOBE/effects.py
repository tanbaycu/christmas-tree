"""Các hiệu ứng tuyết xoáy bên trong quả cầu, khói ống khói, sao trời và chữ LET IT SNOW."""

import numpy as np

from config import (
    C,
    GLOBE_C,
    ICE_BLUE,
    MESSAGE,
    MESSAGE_PX,
    MSG_ICE,
    MSG_WARM,
    N_SNOWFLAKES,
    R_GLOBE,
    SMOKE_COL,
    SNOW_WHITE,
    SNOW_Y,
    STAR_BG_COL,
    T_LIGHTS_ON,
    T_MSG,
    TAU,
    WHITE,
)


def smooth(x):
    """Hàm nội suy smoothstep trên đoạn [0, 1]."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class SnowGlobeEffects:
    """Quản lý 320 bông tuyết bên trong cầu, khói ống khói và sao đêm bên ngoài."""

    def __init__(self, seed=73):
        rng = np.random.default_rng(seed)

        # Khởi tạo 320 hạt tuyết phân bố đều trong bán cầu trên của quả cầu tuyết
        u = rng.random(N_SNOWFLAKES).astype(np.float32)
        v = rng.random(N_SNOWFLAKES).astype(np.float32)
        r = (R_GLOBE - 0.065) * (rng.random(N_SNOWFLAKES).astype(np.float32) ** (1.0 / 3.0))
        th = u * TAU
        phi = np.arccos(2.0 * v - 1.0)
        self.flake_r = r
        self.flake_th = th
        self.flake_y0 = np.clip(float(GLOBE_C[1]) + r * np.cos(phi), SNOW_Y + 0.05, float(GLOBE_C[1]) + R_GLOBE - 0.08)
        self.flake_spd = rng.uniform(0.10, 0.24, N_SNOWFLAKES).astype(np.float32)
        self.flake_swirl = rng.uniform(0.35, 0.95, N_SNOWFLAKES).astype(np.float32)
        self.flake_phase = rng.uniform(0.0, TAU, N_SNOWFLAKES).astype(np.float32)
        self.flake_size = rng.random(N_SNOWFLAKES).astype(np.float32)

        # Khói bốc lên từ ống khói nhà gỗ
        self.n_smoke = 34
        self.smoke_seed = rng.random((self.n_smoke, 4)).astype(np.float32)

        # Bầu trời đêm bên ngoài quả cầu
        self.n_stars = 240
        self.stars = rng.random((self.n_stars, 5)).astype(np.float32)

    def inner_snow_points(self, t):
        """Tính vị trí 3D tức thời của 320 bông tuyết xoáy gọn bên trong quả cầu thủy tinh.

        Đảm bảo mọi hạt luôn thỏa mãn ||p - GLOBE_C|| < R_GLOBE - 0.05 và nằm trên mặt tuyết SNOW_Y,
        đồng thời tăng tốc xoáy nhẹ ngay sau mốc T_LIGHTS_ON như vừa lắc nhẹ quả cầu.
        """
        active = float(smooth((t - T_LIGHTS_ON[0] + 0.5) / 1.1))
        if active <= 0.02:
            return None

        # Cơn lốc mạnh hơn một chút lúc mới kích hoạt rồi dịu thành tuyết rơi êm đềm
        gust = 1.0 + 1.8 * float(np.exp(-((t - T_LIGHTS_ON[0] - 0.8) / 1.5) ** 2))
        y_min = SNOW_Y + 0.04
        y_max = float(GLOBE_C[1]) + R_GLOBE - 0.08
        span = y_max - y_min

        # Rơi tuần hoàn trong phạm vi chiều cao hữu ích, uốn xoáy quanh trục Y
        y = y_min + ((self.flake_y0 - y_min - t * self.flake_spd * (0.7 + 0.3 * gust)) % span)
        # Bán kính tối đa cho phép tại độ cao y để không bao giờ xuyên ra ngoài mặt cầu kính
        dy = y - float(GLOBE_C[1])
        r_limit = np.sqrt(np.maximum((R_GLOBE - 0.055) ** 2 - dy * dy, 0.004))
        rad = np.minimum(self.flake_r * 0.92, r_limit * (0.35 + 0.62 * self.flake_size))

        ang = self.flake_th + t * self.flake_swirl * (0.55 + 0.35 * gust) + 0.35 * np.sin(t * 1.4 + self.flake_phase)
        x = rad * np.cos(ang)
        z = rad * np.sin(ang)
        pts = np.stack([x, y, z], axis=1).astype(np.float32)

        tw = 0.55 + 0.45 * np.sin(t * (2.5 + 3.0 * self.flake_size) + self.flake_phase)
        glyphs = np.where(self.flake_size > 0.72, C("*"), np.where(self.flake_size > 0.35, C("+"), C(".")))
        tint = SNOW_WHITE + (ICE_BLUE - SNOW_WHITE) * (0.30 * (1.0 - self.flake_size))[:, None]
        strength = (0.45 + 0.68 * tw) * active
        return pts, glyphs.astype(np.int32), tint.astype(np.float32), strength.astype(np.float32)

    def chimney_smoke_points(self, t, chimney_world):
        """Sinh các cụm khói trắng xám bay lên uốn lượn từ đỉnh ống khói và tan dần trước đỉnh cầu."""
        on = float(smooth((t - T_LIGHTS_ON[0]) / 0.8))
        if on <= 0.02:
            return None

        s = self.smoke_seed
        age = (t * 0.42 + s[:, 0]) % 1.0
        # Giới hạn độ cao để khói cuộn nhẹ và tan trước khi chạm mặt kính trên
        max_rise = max(0.12, float(GLOBE_C[1]) + R_GLOBE - 0.12 - float(chimney_world[1]))
        rise = age * max_rise
        drift_x = 0.075 * age * np.sin(t * 2.2 + age * 6.0 + s[:, 1] * TAU) + 0.045 * (s[:, 2] - 0.5) * age
        drift_z = 0.055 * age * np.cos(t * 1.9 + age * 5.0 + s[:, 3] * TAU)
        pts = chimney_world[None, :] + np.stack([drift_x, rise, drift_z], axis=1)

        # Kẹp nhẹ vào trong lòng cầu nếu gió đẩy gần thành kính
        rel = pts - GLOBE_C[None, :]
        dist = np.linalg.norm(rel, axis=1, keepdims=True)
        limit = R_GLOBE - 0.07
        pts = np.where(dist > limit, GLOBE_C[None, :] + rel * (limit / np.maximum(dist, 1e-6)), pts)

        fade = smooth(age / 0.14) * (1.0 - smooth((age - 0.52) / 0.48)) * on
        glyphs = np.where(age < 0.35, C("o"), np.where(age < 0.72, C(":"), C(".")))
        rgb = np.tile(SMOKE_COL, (len(age), 1))
        return pts.astype(np.float32), glyphs.astype(np.int32), rgb, (0.78 * fade).astype(np.float32)

    def draw_outer_stars(self, char, col, steady, globe_mask, t):
        """Vẽ sao trời và bụi tuyết đêm ngoài vùng quả cầu thủy tinh."""
        rows, cols = char.shape
        s = self.stars
        # Một nửa đứng yên nhấp nháy như sao, một nửa rơi cực chậm như tuyết đêm xa
        falling = s[:, 4] < 0.45
        cx = ((s[:, 0] + np.where(falling, 0.01 * np.sin(t * 1.1 + s[:, 3] * TAU), 0.0)) % 1.0 * cols).astype(np.int32)
        cy = ((s[:, 1] + np.where(falling, t * (0.025 + 0.03 * s[:, 2]), 0.0)) % 1.0 * rows).astype(np.int32)

        free = (char[cy, cx] == 0) & (~globe_mask[cy, cx]) & (cy < rows - 3)
        if not np.any(free):
            return
        cx, cy, s_ok = cx[free], cy[free], s[free]
        tw = 0.35 + 0.65 * np.clip(np.sin(t * (1.5 + 3.2 * s_ok[:, 2]) + s_ok[:, 3] * 40.0), 0.0, 1.0) ** 2
        bright = (0.20 + 0.68 * s_ok[:, 2]) * tw
        glyphs = np.where(bright > 0.62, C("*"), np.where(bright > 0.34, C("+"), C(".")))
        tint = STAR_BG_COL[(s_ok[:, 3] * 3).astype(np.int32) % 3]
        char[cy, cx] = glyphs
        col[cy, cx] = tint * bright[:, None]
        steady[cy, cx] = False


def message_px(width):
    """Cỡ chữ thông điệp tỉ lệ theo chiều rộng cửa sổ."""
    return max(9, round(MESSAGE_PX * width / 791))


def snow_message(char, col, t, cw, ch, row_y):
    """Tạo hiệu ứng gõ chữ 'L E T   I T   S N O W' dưới chân đế gỗ, ánh xanh băng & đỏ ấm."""
    if t < T_MSG:
        return None
    rows, cols = char.shape
    size = message_px(cols * cw)
    advance = 0.62 * size
    x0 = (cols * cw - advance * len(MESSAGE)) * 0.5
    c0 = max(0, int(x0 // cw) - 2)
    c1 = min(cols, int((x0 + advance * len(MESSAGE)) // cw) + 3)
    reach = max(1, int(np.ceil(0.75 * size / ch)))
    char[max(row_y - reach, 0) : min(row_y + reach + 1, rows), c0:c1] = 0
    col[max(row_y - reach, 0) : min(row_y + reach + 1, rows), c0:c1] = 0

    shown = min(len(MESSAGE), int((t - T_MSG) * 10.0))
    letters = []
    for i, ch_txt in enumerate(MESSAGE[:shown]):
        if ch_txt == " ":
            continue
        fresh = float(np.clip(1.0 - ((t - T_MSG) * 10.0 - i) / 3.0, 0.0, 1.0))
        shimmer = float(np.clip(np.sin(t * 2.8 - i * 0.5), 0.0, 1.0) ** 5)
        # Chữ LET IT ấm áp san hô-đỏ, chữ SNOW xanh băng tuyết (tương phản đẹp trên nền đêm)
        base = MSG_WARM if i < 12 else MSG_ICE
        tint = base + (WHITE - base) * max(fresh, 0.78 * shimmer)
        letters.append((ch_txt, x0 + advance * (i + 0.5), np.clip(tint, 0.0, 1.0)))
    return {"size": size, "y": (row_y + 0.5) * ch, "letters": letters}
