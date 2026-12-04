"""Các hiệu ứng hạt, tia sáng sao, tuyết rơi và dòng chữ chúc mừng cho Christmas Tree."""

import numpy as np

from config import (
    C,
    FLOOR_Y,
    GOLD,
    GOLD_BRIGHT,
    MESSAGE,
    MESSAGE_PX,
    MSG_GOLD,
    MSG_RED,
    SNOW_COL,
    STAR_BG_COL,
    STAR_Y,
    T_GROW,
    T_MSG,
    T_STAR,
    TAU,
    WHITE,
)


def smooth(x):
    """Hàm nội suy mượt smoothstep trên đoạn [0, 1]."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def put_cell(char, col, y, x, glyph, rgb, strength):
    """Ghi một ký tự kèm màu nhân cường độ nếu nằm trong phạm vi lưới."""
    if 0 <= y < char.shape[0] and 0 <= x < char.shape[1]:
        char[y, x] = glyph
        col[y, x] = np.asarray(rgb, dtype=np.float32) * strength


def starburst(char, col, cy, cx, reach, rgb, strength=1.0, cell_ratio=0.66, t=0.0):
    """Vẽ quầng tia sáng 8 hướng bằng ký tự (- | / \\) quanh nguồn sáng mạnh.

    Lưu ý tỉ lệ ô chữ (cw / ch < 1): cần chia chiều ngang cho cell_ratio khi tính
    bước vẽ để tia sáng tỏa tròn cân đối trên màn hình thay vì bị dẹt ngang.
    """
    rows, cols = char.shape
    rgb = np.asarray(rgb, dtype=np.float32)
    pulse = 1.0 + 0.14 * np.sin(t * 7.5)
    # 4 hướng chính dài và 4 hướng chéo ngắn hơn tạo cảm giác lóe ống kính
    arms = [
        (0, 1, C("-"), 1.0, 1.0),
        (0, -1, C("-"), 1.0, 1.0),
        (1, 0, C("|"), 0.85, 1.0),
        (-1, 0, C("|"), 0.85, 1.0),
        (1, 1, C("\\"), 0.55, 0.72),
        (-1, -1, C("\\"), 0.55, 0.72),
        (1, -1, C("/"), 0.55, 0.72),
        (-1, 1, C("/"), 0.55, 0.72),
    ]
    x_step_scale = max(1.0, 1.0 / max(cell_ratio, 0.4))
    for dy, dx, stroke, len_k, gain in arms:
        steps = max(1, int(round(reach * len_k * pulse)))
        for dist in range(1, steps + 1):
            fade = (1.0 - dist / (steps + 1.0)) * strength * gain
            yy = cy + dy * dist
            xx = cx + int(round(dx * dist * (x_step_scale if dy == 0 else 1.0)))
            if 0 <= yy < rows and 0 <= xx < cols and col[yy, xx].max() < fade:
                char[yy, xx] = stroke
                col[yy, xx] = rgb * fade
    put_cell(char, col, cy, cx, C("*"), rgb, 1.35 * strength)


class TreeEffects:
    """Quản lý trạng thái ngẫu nhiên cố định của tuyết, sao nền, vòng ma thuật và pháo sáng."""

    def __init__(self, seed=91):
        rng = np.random.default_rng(seed)
        # Bông tuyết và sao nền rơi nhẹ khắp không gian bầu trời đêm
        self.n_snow = 240
        self.snow = rng.random((self.n_snow, 6)).astype(np.float32)

        # Vòng hạt sáng xoay quanh gốc cây trong giai đoạn cây đang mọc
        self.n_ring = 180
        self.ring = rng.random((self.n_ring, 3)).astype(np.float32)

        # Chùm 96 tia lửa vàng bung ra khi ngôi sao đỉnh bừng sáng tại T_STAR
        n_sp = 96
        ang = rng.uniform(0.0, TAU, n_sp)
        elev = rng.uniform(-0.35, 0.95, n_sp)
        spd = rng.uniform(0.45, 1.35, n_sp)
        self.spark_vel = np.stack(
            [np.cos(elev) * np.cos(ang) * spd, np.sin(elev) * spd, np.cos(elev) * np.sin(ang) * spd],
            axis=1,
        ).astype(np.float32)
        self.spark_life = rng.uniform(1.0, 1.9, n_sp).astype(np.float32)
        self.spark_hot = rng.random(n_sp).astype(np.float32)

    def draw_snow_and_stars(self, char, col, steady, t):
        """Vẽ sao trời lấp lánh và bông tuyết rơi nhẹ vào những ô nền đang trống."""
        rows, cols = char.shape
        s = self.snow
        # Nửa trên thiên về sao nhấp nháy chậm, toàn khung có tuyết bay chéo nhẹ theo gió
        is_flake = s[:, 5] < 0.65
        speed_y = np.where(is_flake, 0.045 + 0.065 * s[:, 2], 0.004 * s[:, 2])
        drift_x = np.where(is_flake, 0.015 * np.sin(t * (1.2 + 1.8 * s[:, 3]) + s[:, 4] * TAU), 0.0)
        cx = ((s[:, 0] + drift_x + np.where(is_flake, t * 0.008, 0.0)) % 1.0 * cols).astype(np.int32)
        cy = ((s[:, 1] + t * speed_y) % 1.0 * rows).astype(np.int32)

        # Giữ khoảng thoáng phía dưới cho dòng chữ chúc mừng và HUD
        free = (char[cy, cx] == 0) & (cy < rows - 3)
        if not np.any(free):
            return
        cx, cy = cx[free], cy[free]
        s_ok = s[free]
        fl_ok = is_flake[free]

        twinkle = 0.45 + 0.55 * np.clip(np.sin(t * (2.2 + 3.8 * s_ok[:, 3]) + s_ok[:, 4] * 40.0), 0.0, 1.0) ** 2
        bright = np.where(fl_ok, (0.32 + 0.55 * s_ok[:, 2]) * (0.75 + 0.25 * twinkle), 0.25 + 0.75 * twinkle * s_ok[:, 2])
        glyphs = np.where(
            fl_ok,
            np.where(s_ok[:, 2] > 0.72, C("*"), np.where(s_ok[:, 2] > 0.38, C("+"), C("."))),
            np.where(bright > 0.72, C("*"), np.where(bright > 0.42, C("+"), C("."))),
        )
        tint = np.where(fl_ok[:, None], SNOW_COL, STAR_BG_COL[(s_ok[:, 4] * 3).astype(np.int32) % 3])
        char[cy, cx] = glyphs
        col[cy, cx] = tint * bright[:, None]
        steady[cy, cx] = False

    def magic_ring_points(self, t):
        """Trả về tọa độ thế giới, ký tự, màu và độ sáng của vòng hạt quanh gốc lúc mọc cây."""
        fade = float(1.0 - smooth((t - T_GROW[1] + 0.4) / 1.4)) * float(smooth(t / 0.45))
        if fade <= 0.02:
            return None
        r = self.ring
        ang = r[:, 0] * TAU + t * 1.15
        rad = 0.62 + 0.42 * r[:, 1]
        y = FLOOR_Y + 0.03 + 0.36 * r[:, 2] * (0.5 + 0.5 * np.sin(t * 2.5 + ang))
        pts = np.stack([rad * np.cos(ang), y, rad * np.sin(ang)], axis=1).astype(np.float32)
        tw = np.clip(np.sin(t * (3.5 + 4.0 * r[:, 2]) + r[:, 1] * 30.0), 0.0, 1.0) ** 2 * fade
        glyphs = np.where(tw > 0.55, C("*"), np.where(tw > 0.28, C("+"), C(".")))
        rgb = GOLD + (WHITE - GOLD) * np.clip(tw, 0.0, 1.0)[:, None]
        return pts, glyphs, rgb, 0.35 + 0.95 * tw

    def star_sparks_points(self, t):
        """Trả về đám mây tia lửa bung ra từ đỉnh sao ngay khi ngôi sao bừng sáng."""
        age = t - T_STAR
        if not 0.0 <= age < 2.1:
            return None
        drag = 1.65
        gone = (1.0 - np.exp(-drag * age)) / drag
        origin = np.array([0.0, STAR_Y, 0.0], dtype=np.float32)
        pts = origin + self.spark_vel * gone - np.array([0.0, 0.42 * age * age, 0.0], dtype=np.float32)
        alive = age < self.spark_life
        if not np.any(alive):
            return None
        fade = np.clip(1.0 - age / self.spark_life[alive], 0.0, 1.0) ** 1.15
        flick = np.where(
            age > 0.6 * self.spark_life[alive],
            0.35 + 0.65 * ((np.floor(age * 20.0 + self.spark_hot[alive] * 9.0) % 2.0) > 0.5),
            1.0,
        )
        cool = float(smooth(age / 0.55))
        base = np.where(self.spark_hot[alive, None] > 0.45, GOLD_BRIGHT, GOLD)
        rgb = WHITE * (1.0 - cool) + base * cool
        glyph = C("*") if age < 0.35 else (C("+") if age < 0.95 else C("."))
        return pts[alive], np.full(int(alive.sum()), glyph, dtype=np.int32), rgb, fade * flick * 1.25


def message_px(width):
    """Tỉ lệ cỡ chữ thông điệp tương thích với chiều rộng cửa sổ."""
    return max(9, round(MESSAGE_PX * width / 792))


def festive_message(char, col, t, cw, ch, row_y):
    """Tính toán dòng chữ gõ từng ký tự 'M E R R Y   C H R I S T M A S' dưới gốc cây.

    Xóa dải ô lưới phía sau dòng chữ để chữ nổi bật sạch sẽ, còn việc blit chữ
    bằng font lớn sẽ do Renderer đảm nhiệm trước bước glow để chữ cũng phát sáng.
    """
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

    shown = min(len(MESSAGE), int((t - T_MSG) * 11.0))
    letters = []
    for i, ch_txt in enumerate(MESSAGE[:shown]):
        if ch_txt == " ":
            continue
        fresh = float(np.clip(1.0 - ((t - T_MSG) * 11.0 - i) / 3.2, 0.0, 1.0))
        shimmer = float(np.clip(np.sin(t * 3.0 - i * 0.45), 0.0, 1.0) ** 5)
        # Xen kẽ nhẹ giữa vàng Giáng sinh và đỏ lễ hội theo từ MERRY / CHRISTMAS
        base = MSG_RED if i < 9 else MSG_GOLD
        tint = base + (WHITE - base) * max(fresh, 0.72 * shimmer)
        letters.append((ch_txt, x0 + advance * (i + 0.5), np.clip(tint, 0.0, 1.0)))
    return {"size": size, "y": (row_y + 0.5) * ch, "letters": letters}
