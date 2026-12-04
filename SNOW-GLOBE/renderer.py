"""Bộ render 3D point-cloud + vòm cầu thủy tinh giải tích + motion trail + double glow cho Snow Globe."""

import numpy as np
import pygame

from config import (
    C,
    CH,
    COLS,
    CW,
    EYE_POS,
    FILL,
    FONT_PX,
    GLASS_RIM,
    GLASS_SPEC,
    GLOBE_C,
    HINT,
    HUD_ACCENT,
    HUD_DIM,
    HUD_SIGN,
    MONO,
    N_SNOWFLAKES,
    PART_PEDESTAL,
    PART_PLAQUE,
    PED_TOP_Y,
    R_GLOBE,
    ROWS,
    SIGN_TEXT,
    SLOPE,
    SPIN_SPEED,
    START_YAW,
    T_GLASS,
    T_LIGHTS_ON,
    T_SPIN,
    TARGET,
    TRAIL,
    WHITE,
    WINDOW_WARM,
    ZOOM,
)
from effects import SnowGlobeEffects, message_px, smooth, snow_message
from geometry import GLOBE_GEO, unit

# Hệ trục camera cố định nhìn hơi chếch từ trên xuống quả cầu
_FWD = unit(TARGET - EYE_POS)
_RIGHT = unit(np.cross(_FWD, np.array([0.0, 1.0, 0.0], dtype=np.float32)))
_UP = np.cross(_RIGHT, _FWD)
BASIS = np.stack([_RIGHT, _UP, _FWD]).astype(np.float32)
EYE_CAM = (BASIS @ EYE_POS).astype(np.float32)
VIEW = unit(EYE_POS - TARGET)
KEY_LIGHT = unit(np.array([-0.46, 0.64, 0.62], dtype=np.float32))
HALF_VEC = unit(KEY_LIGHT + VIEW)

_HASH_CACHE = {}


def cell_hash(rows, cols):
    """Bảng băm tọa độ cố định chống tạo sọc khi chọn ký tự lấp đầy."""
    key = (rows, cols)
    if key not in _HASH_CACHE:
        r, c = np.mgrid[0:rows, 0:cols]
        _HASH_CACHE[key] = ((r * 7919 + c * 104729) % 9973).astype(np.int32)
    return _HASH_CACHE[key]


def slope_char(dx, dy):
    """Chuyển hướng tiếp tuyến trên màn hình (trục y hướng lên) thành ký tự nét - / | \\."""
    ang = np.degrees(np.arctan2(dy, dx)) % 180.0
    return SLOPE[np.digitize(ang, [25.0, 72.0, 108.0, 155.0])]


def outline_letter(gx, gy):
    """Chọn ký tự viền theo vector pháp tuyến hướng ra ngoài biên."""
    ax, ay = np.abs(gx), np.abs(gy)
    ch = np.where(
        ax > 2.0 * ay,
        C("|"),
        np.where(
            ay > 2.0 * ax,
            np.where(gy > 0.0, C("_"), C("-")),
            np.where(gx * gy > 0.0, C("/"), C("\\")),
        ),
    )
    return np.where((ax + ay) == 0.0, C("+"), ch)


def yaw_at(t):
    """Góc xoay bàn xoay theo thời gian: dừng cho tới T_SPIN rồi quay đều 360 độ."""
    u = max(t - T_SPIN, 0.0)
    return START_YAW + SPIN_SPEED * (0.5 * u * u if u < 1.0 else u - 0.5)


def project_cam(cam, cols, rows, aspect):
    """Chiếu phối cảnh camera-space sang tọa độ lưới (sx, sy) và độ sâu z."""
    z = cam[..., 2]
    zz = np.maximum(z, 0.25)
    sx = (0.5 + cam[..., 0] / zz * ZOOM * 0.5) * cols
    sy = (0.5 - cam[..., 1] / zz * ZOOM * 0.5 * aspect) * rows
    return sx, sy, z


def _rasterize_diorama(cam, lum, rgb, part, glyph, cols, rows, aspect, t):
    """Rasterize tiểu cảnh & đế gỗ bằng z-buffer kèm dò biên 8 láng giềng tách rạch ròi mái/tường/cây."""
    if len(cam) == 0:
        return (
            np.zeros((rows, cols), dtype=np.int32),
            np.zeros((rows, cols, 3), dtype=np.float32),
            np.full((rows, cols), np.inf, dtype=np.float32),
            np.zeros((rows, cols), dtype=bool),
            np.full((rows, cols), -1, dtype=np.int32),
        )

    sx, sy, z = project_cam(cam, cols, rows, aspect)
    ok = np.flatnonzero((sx >= 0) & (sx < cols) & (sy >= 0) & (sy < rows) & (z > 0.3))
    order = ok[np.argsort(-z[ok])]
    gi = np.full((rows, cols), -1, dtype=np.int32)
    gi[sy[order].astype(np.int32), sx[order].astype(np.int32)] = order

    body = gi >= 0
    g = np.maximum(gi, 0)
    prt = np.where(body, part[g], -1)
    dep = np.where(body, z[g], np.inf)
    own = np.where(body, glyph[g], -1)
    solid = body & (own < 0)

    pp = np.pad(prt, 1, constant_values=-1)
    pd = np.pad(dep, 1, constant_values=np.inf)
    edge = np.zeros_like(body)
    gx = np.zeros((rows, cols), dtype=np.float32)
    gy = np.zeros((rows, cols), dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nb = pp[1 + dy : rows + 1 + dy, 1 + dx : cols + 1 + dx]
            nz = pd[1 + dy : rows + 1 + dy, 1 + dx : cols + 1 + dx]
            other = (nb >= 0) & (nb != prt)
            # Luôn kẻ viền phân cách rõ giữa mái tuyết, tường nhà, ống khói, cây thông và đế gỗ
            seam = other & (prt != nb) & (nz >= dep - 0.01)
            out = solid & ((nb < 0) | seam | (other & (nz > dep + 0.035)))
            gx += dx * out
            gy += dy * out
            if dx == 0 or dy == 0:
                edge |= out

    h = cell_hash(rows, cols)
    L = np.where(body, lum[g], 0.0)
    level = np.clip(((L - 0.30) * 3.9).astype(np.int32), 0, 3)
    inside = FILL[level, (h + (t * 3.5 + h % 11).astype(np.int32)) % 12]

    char = np.where(body, np.where(own >= 0, own, np.where(edge, outline_letter(gx, gy), inside)), 0)
    bright = np.where(
        own >= 0,
        L,
        np.where(edge, np.maximum(0.84, L), np.clip(0.42 + 0.58 * L / 0.90, 0.42, 1.25)),
    )
    col = np.where(body[..., None], rgb[g] * np.minimum(bright, 1.48)[..., None], 0.0)
    return char.astype(np.int32), col.astype(np.float32), dep.astype(np.float32), body, prt


def _build_glass_cache(cols, rows, aspect, cell_ratio):
    """Tiền tính toàn bộ hình học chiếu 2D của vòm cầu thủy tinh một lần để tăng tốc FPS.

    Do camera và tâm cầu đứng yên (chỉ tiểu cảnh bên trong xoay), việc lưu sẵn
    viền cầu tiếp tuyến và các dải phản quang cong giúp tránh gọi arctan2/mgrid mỗi frame.
    """
    c_cam = GLOBE_C @ BASIS.T - EYE_CAM
    dist = float(np.linalg.norm(c_cam))
    cx, cy, _ = project_cam(c_cam[None], cols, rows, aspect)
    cx, cy = float(cx[0]), float(cy[0])

    r_tan = R_GLOBE / np.sqrt(max(dist * dist - R_GLOBE * R_GLOBE, 0.05))
    rx = r_tan * ZOOM * 0.5 * cols
    ry = r_tan * ZOOM * 0.5 * aspect * rows

    rr, cc = np.mgrid[0:rows, 0:cols]
    nx = (cc + 0.5 - cx) / max(rx, 1.0)
    ny = (rr + 0.5 - cy) / max(ry, 1.0)
    r_norm = np.hypot(nx, ny)
    globe_mask = r_norm <= 1.03

    ped_cam = np.array([[0.0, PED_TOP_Y - 0.02, 0.0]], dtype=np.float32) @ BASIS.T - EYE_CAM
    _, ped_y, _ = project_cam(ped_cam, cols, rows, aspect)
    ped_row = float(ped_y[0])
    up_frac = np.clip((ped_row - (rr + 0.5)) / max(ped_row - (cy - ry), 1.0), 0.0, 1.0).astype(np.float32)

    # Viền tròn kính sắc nét mảnh (~1 ký tự) bằng nét tiếp tuyến (- / | \)
    rim_geom = (np.abs(r_norm - 1.0) < 0.0145) & (rr < ped_row + 1.5)
    rim_y, rim_x = np.nonzero(rim_geom)
    rim_chars = slope_char(ny[rim_y, rim_x] * rx * cell_ratio, nx[rim_y, rim_x] * ry)
    rim_light = np.clip(0.62 - 0.34 * nx[rim_y, rim_x] - 0.28 * ny[rim_y, rim_x], 0.38, 1.05).astype(np.float32)

    # Vành Fresnel chấm nhẹ bên trong rìa kính
    h = cell_hash(rows, cols)
    sheen_geom = (r_norm > 0.942) & (r_norm <= 0.980) & (rr < ped_row) & ((h % 3) == 0)
    sheen_y, sheen_x = np.nonzero(sheen_geom)

    # Hai cung phản quang cong giữ cố định theo nguồn sáng thật
    ang = np.arctan2(-ny, nx)
    arc1_geom = (np.abs(r_norm - 0.875) < 0.014) & (ang > np.radians(120.0)) & (ang < np.radians(156.0))
    a1_y, a1_x = np.nonzero(arc1_geom)
    a1_chars = slope_char(ny[a1_y, a1_x] * rx * cell_ratio, nx[a1_y, a1_x] * ry)
    a1_fall = np.sin(np.pi * (ang[a1_y, a1_x] - np.radians(120.0)) / np.radians(36.0)).astype(np.float32)

    arc2_geom = (np.abs(r_norm - 0.895) < 0.012) & (ang > np.radians(-36.0)) & (ang < np.radians(-10.0)) & (rr < ped_row - 2)
    a2_y, a2_x = np.nonzero(arc2_geom)
    a2_chars = slope_char(ny[a2_y, a2_x] * rx * cell_ratio, nx[a2_y, a2_x] * ry)

    return dict(
        globe_mask=globe_mask,
        up_frac=up_frac,
        rim=(rim_y, rim_x, rim_chars, rim_light),
        sheen=(sheen_y, sheen_x),
        arc1=(a1_y, a1_x, a1_chars, a1_fall),
        arc2=(a2_y, a2_x, a2_chars),
    )


def _draw_glass_sphere(char, col, prt, gcache, t):
    """Vẽ lớp kính cầu thủy tinh từ bộ nhớ đệm hình học đã tiền tính."""
    globe_mask = gcache["globe_mask"]
    glass_p = float(smooth((t - T_GLASS[0]) / (T_GLASS[1] - T_GLASS[0])))
    if glass_p <= 0.01:
        return globe_mask

    up_frac = gcache["up_frac"]
    is_ped = (prt == PART_PEDESTAL) | (prt == PART_PLAQUE)

    # 1. Viền tròn kính sắc nét kèm luồng sáng quét đóng vòm cầu lúc T_GLASS
    ry, rx, rch, rlight = gcache["rim"]
    u_r = up_frac[ry, rx]
    keep_r = (~is_ped[ry, rx]) & (u_r <= glass_p)
    if np.any(keep_r):
        ry_k, rx_k, ch_k, li_k, u_k = ry[keep_r], rx[keep_r], rch[keep_r], rlight[keep_r], u_r[keep_r]
        sw = np.exp(-((u_k - glass_p) / 0.07) ** 2) * (1.0 if glass_p < 0.995 else 0.0)
        base_c = GLASS_RIM * li_k[:, None]
        rim_rgb = base_c + (WHITE - base_c) * (0.85 * sw)[:, None]
        char[ry_k, rx_k] = ch_k
        col[ry_k, rx_k] = rim_rgb * (0.98 + 0.65 * sw)[:, None]

    # 2. Vành Fresnel chấm mờ ở ô trống
    sy, sx = gcache["sheen"]
    keep_s = (char[sy, sx] == 0) & (up_frac[sy, sx] <= glass_p)
    if np.any(keep_s):
        char[sy[keep_s], sx[keep_s]] = C(".")
        col[sy[keep_s], sx[keep_s]] = GLASS_RIM * 0.40

    # 3. Hai cung phản xạ cong đặc trưng trên mặt kính
    a1y, a1x, a1ch, a1f = gcache["arc1"]
    k1 = (char[a1y, a1x] == 0) & (up_frac[a1y, a1x] <= glass_p)
    if np.any(k1):
        char[a1y[k1], a1x[k1]] = a1ch[k1]
        col[a1y[k1], a1x[k1]] = GLASS_SPEC * (0.45 + 0.55 * a1f[k1])[:, None]

    a2y, a2x, a2ch = gcache["arc2"]
    k2 = (char[a2y, a2x] == 0) & (up_frac[a2y, a2x] <= glass_p)
    if np.any(k2):
        char[a2y[k2], a2x[k2]] = a2ch[k2]
        col[a2y[k2], a2x[k2]] = GLASS_RIM * 0.46

    return globe_mask


class Renderer:
    """Bộ render đầy đủ của ASCII Snow Globe (tương thích interface chuẩn của dự án)."""

    def __init__(self, cols=COLS, rows=ROWS, cw=CW, ch=CH, font_px=FONT_PX, hud_px=15, hint=True):
        pygame.font.init()
        self.cols, self.rows, self.cw, self.ch = cols, rows, cw, ch
        self.w, self.h = cols * cw, rows * ch
        self.hint = hint
        self.last_t = None

        # Pre-bake glyph atlas 95 ký tự in được vào mảng (95, ch, cw, 3)
        font = pygame.font.SysFont(MONO, font_px)
        cells = []
        for code in range(32, 127):
            s = pygame.Surface((cw, ch))
            g = font.render(chr(code), True, (255, 255, 255))
            s.blit(g, ((cw - g.get_width()) // 2, (ch - g.get_height()) // 2))
            cells.append(pygame.surfarray.array3d(s).transpose(1, 0, 2))
        self.atlas = np.stack(cells).astype(np.uint8)

        self.art = pygame.Surface((self.w, self.h))
        self.trail = pygame.Surface((self.w, self.h))
        self.moving_s = pygame.Surface((self.w, self.h))
        self.still_s = pygame.Surface((self.w, self.h))
        self.out = pygame.Surface((self.w, self.h))
        self._glow_up = pygame.Surface((self.w, self.h))
        self.tint_surf = pygame.Surface((cols, rows))

        self.small = pygame.font.SysFont(MONO, hud_px)
        self.big = pygame.font.SysFont(MONO, message_px(self.w), bold=True)
        self.hud_gap = int(hud_px * 1.45)
        self._sign_surf = self.small.render(SIGN_TEXT, True, HUD_SIGN)
        self._hint_surf = self.small.render(HINT, True, HUD_DIM) if hint else None
        self._msg_glyphs = {ch: self.big.render(ch, True, (255, 255, 255)) for ch in set("LET IT SNOW") if ch != " "}
        self.fx = SnowGlobeEffects()
        self.glass_cache = _build_glass_cache(cols, rows, self.w / self.h, cw / ch)

    def _build_frame(self, t):
        """Tính toàn bộ lưới ký tự và màu sắc của Snow Globe tại thời điểm t."""
        cols, rows = self.cols, self.rows
        aspect = self.w / self.h
        cell_ratio = self.cw / self.ch
        geo = GLOBE_GEO

        # Hiệu ứng rung nhẹ quả cầu khi đèn bật sáng để tạo cảm giác "lắc quả cầu tuyết"
        shake_env = float(np.exp(-((t - T_LIGHTS_ON[0] - 0.35) / 0.45) ** 2))
        shake_x = 0.032 * shake_env * np.sin(t * 26.0)
        shake_roll = 0.035 * shake_env * np.sin(t * 26.0)

        yaw = yaw_at(t)
        cy, sy = np.cos(yaw), np.sin(yaw)
        rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        cr, sr = np.cos(shake_roll), np.sin(shake_roll)
        rot_z = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        rot = rot_z @ rot_y
        mat = BASIS @ rot
        shift = np.array([shake_x, 0.0, 0.0], dtype=np.float32)

        # 1. Độ sáng tổng thể của đèn bên trong cabin & ánh vàng hắt ra sân tuyết
        win_on = float(smooth((t - T_LIGHTS_ON[0]) / 0.75))
        warm_flicker = 0.94 + 0.06 * np.sin(t * 6.5)

        # Backface culling nhanh: giữ lại các mặt hướng về phía camera giúp tăng gấp đôi FPS
        toward = rot.T @ VIEW
        facing = (geo.n @ toward) > -0.25
        vis = np.flatnonzero((t >= geo.appear) & facing)
        age = t - geo.appear[vis]
        pos_w = geo.p[vis] @ rot.T + shift
        cam = pos_w @ BASIS.T - EYE_CAM
        n_world = geo.n[vis] @ rot.T

        diff = np.clip(n_world @ KEY_LIGHT, 0.0, 1.0)
        spec = np.clip(n_world @ HALF_VEC, 0.0, 1.0) ** 22
        lum = 0.46 + 0.52 * diff + geo.gloss[vis] * spec
        rgb = geo.rgb[vis].copy()
        part = geo.part[vis]
        glyph = geo.glyph[vis].copy()

        # Cửa sổ tự phát sáng ấm rực khi đèn bật, lúc trước đó tối dịu như kính ban đêm
        em = geo.emissive[vis]
        is_em = em > 0.05
        if np.any(is_em):
            lit_k = win_on * warm_flicker
            lum[is_em] = 0.25 + em[is_em] * 1.15 * lit_k
            rgb[is_em] = rgb[is_em] * (0.28 + 0.82 * lit_k)
            # Cửa sổ sáng dùng ký tự đậm # để nhìn ấm và rõ khung kính
            bright_win = is_em & (lit_k > 0.45)
            glyph[bright_win] = C("#")

        # Ánh vàng hắt từ cửa sổ xuống mặt sân tuyết phía trước cabin
        if win_on > 0.02:
            is_snow = (vis >= geo.snow_start) & (vis < geo.snow_end)
            if np.any(is_snow):
                spill = geo.yard_spill[vis[is_snow] - geo.snow_start] * win_on * warm_flicker
                rgb[is_snow] = rgb[is_snow] + (WINDOW_WARM - rgb[is_snow]) * (0.58 * spill)[:, None]
                lum[is_snow] = lum[is_snow] + 0.28 * spill

        # Rìa dựng hình sáng trắng khi các lớp tiểu cảnh đang mọc lên
        fresh = age < 0.14
        if np.any(fresh):
            glyph[fresh] = C("*")
            lum[fresh] = 1.25
            rgb[fresh] = WHITE

        # 2. Gộp dây đèn hiên mái nhà nhiều màu vào z-buffer
        el = geo.eave_lights
        el_on = smooth((t - el["appear"]) / 0.30)
        el_vis = np.flatnonzero(el_on > 0.05)
        n_lights = int((el_on > 0.35).sum())
        if len(el_vis) > 0:
            el_cam = (el["pos"][el_vis] @ rot.T + shift) @ BASIS.T - EYE_CAM
            el_cam[:, 2] -= 0.035
            tw = 0.68 + 0.32 * np.sin(t * 4.2 + el["phase"][el_vis])
            el_rgb = el["rgb"][el_vis] + (WHITE - el["rgb"][el_vis]) * (0.35 * tw)[:, None]
            el_lum = (0.85 + 0.65 * tw) * el_on[el_vis]
            el_g = np.where(tw > 0.85, C("*"), C("o")).astype(np.int32)

            cam = np.concatenate([cam, el_cam])
            lum = np.concatenate([lum, el_lum])
            rgb = np.concatenate([rgb, el_rgb])
            part = np.concatenate([part, np.full(len(el_vis), geo.light_part, dtype=np.int32)])
            glyph = np.concatenate([glyph, el_g])

        # 3. Rasterize tiểu cảnh & đế gỗ
        char, col, dep, body, prt = _rasterize_diorama(cam, lum, rgb, part, glyph, cols, rows, aspect, t)
        steady = body.copy()

        # 4. Vẽ khói ống khói và 320 bông tuyết xoáy bên trong lòng cầu (có z-test với nhà & cây)
        def _splat_inside(pack):
            if pack is None:
                return 0
            pts, gs, cs, ks = pack
            pc = (pts + shift) @ BASIS.T - EYE_CAM
            sx_, sy_, sz_ = project_cam(pc, cols, rows, aspect)
            ix, iy = np.floor(sx_).astype(np.int32), np.floor(sy_).astype(np.int32)
            ok = np.flatnonzero((ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows) & (sz_ > 0.3) & (ks > 0.05))
            ok = ok[sz_[ok] < dep[iy[ok], ix[ok]] + 0.03]
            if len(ok) == 0:
                return 0
            # Sắp xếp hạt sáng vẽ sau để bông tuyết rõ nổi hơn
            ok = ok[np.argsort(ks[ok])]
            char[iy[ok], ix[ok]] = gs[ok]
            col[iy[ok], ix[ok]] = cs[ok] * ks[ok, None]
            steady[iy[ok], ix[ok]] = False
            return len(ok)

        chimney_world = geo.chimney_top @ rot.T
        _splat_inside(self.fx.chimney_smoke_points(t, chimney_world))
        snow_pack = self.fx.inner_snow_points(t)
        snow_active = N_SNOWFLAKES if snow_pack is not None else 0
        _splat_inside(snow_pack)

        # 5. Vẽ vòm cầu thủy tinh giải tích (viền tròn mảnh sắc nét + phản quang cong)
        globe_mask = _draw_glass_sphere(char, col, prt, self.glass_cache, t)
        steady = steady | (globe_mask & (char > 0) & ~(~steady))

        # 6. Sao đêm và bụi tuyết bên ngoài quả cầu
        self.fx.draw_outer_stars(char, col, steady, globe_mask, t)

        # 7. Thông điệp LET IT SNOW nằm gọn trong dải nền đen phía dưới chân đế gỗ
        msg = snow_message(char, col, t, self.cw, self.ch, row_y=int(rows * 0.818))
        info = {
            "deg": float(np.degrees(yaw) % 360.0),
            "lights": n_lights,
            "snowflakes": snow_active,
            "letters": int((char > 0).sum()),
            "message": msg,
        }
        return char, col, steady, info

    @staticmethod
    def _blur(src, size, radius):
        small = pygame.transform.smoothscale(src, size)
        if hasattr(pygame.transform, "gaussian_blur"):
            small = pygame.transform.gaussian_blur(small, max(1, radius))
        return small

    def _glow(self, src):
        """Phát sáng 2 tầng gộp tại 1/6 và 1/12 rồi tái sử dụng buffer full-size."""
        w, h = self.w, self.h
        gw, gh = w // 6, h // 6
        tight = self._blur(src, (gw, gh), 2)
        wide = self._blur(tight, (w // 12, h // 12), 2)
        tight.fill((int(255 * 0.72),) * 3, special_flags=pygame.BLEND_MULT)
        wide_up = pygame.transform.smoothscale(wide, (gw, gh))
        wide_up.fill((int(255 * 0.44),) * 3, special_flags=pygame.BLEND_MULT)
        tight.blit(wide_up, (0, 0), special_flags=pygame.BLEND_ADD)
        pygame.transform.smoothscale(tight, (w, h), self._glow_up)
        self.out.blit(self._glow_up, (0, 0), special_flags=pygame.BLEND_ADD)

    def _tinted(self, col, target):
        rgb_u8 = (np.clip(col, 0.0, 1.0) * 255.0).astype(np.uint8).transpose(1, 0, 2)
        pygame.surfarray.blit_array(self.tint_surf, rgb_u8)
        pygame.transform.scale(self.tint_surf, (self.w, self.h), target)
        target.blit(self.art, (0, 0), special_flags=pygame.BLEND_MULT)
        return target

    def draw(self, t):
        """Vẽ hoàn chỉnh một frame tại thời điểm t và trả về pygame.Surface."""
        w, h = self.w, self.h
        char, col, steady, info = self._build_frame(t)
        char = np.clip(char, 0, 94)

        grid_px = self.atlas[char].transpose(1, 3, 0, 2, 4).reshape(w, h, 3)
        pygame.surfarray.blit_array(self.art, grid_px)

        if self.last_t is None or t < self.last_t:
            self.trail.fill((0, 0, 0))
        self.last_t = t

        self.trail.fill((int(TRAIL * 255),) * 3, special_flags=pygame.BLEND_MULT)
        self.trail.blit(self._tinted(col * (~steady)[..., None], self.moving_s), (0, 0), special_flags=pygame.BLEND_MAX)

        self.out.fill((0, 0, 0))
        self.out.blit(self.trail, (0, 0))
        self.out.blit(self._tinted(col * steady[..., None], self.still_s), (0, 0), special_flags=pygame.BLEND_MAX)

        if info["message"]:
            m = info["message"]
            for letter, x_pos, rgb_val in m["letters"]:
                base_g = self._msg_glyphs.get(letter)
                if base_g is None:
                    base_g = self.big.render(letter, True, (255, 255, 255))
                    self._msg_glyphs[letter] = base_g
                glyph_s = base_g.copy()
                glyph_s.fill((int(255 * rgb_val[0]), int(255 * rgb_val[1]), int(255 * rgb_val[2]), 255), special_flags=pygame.BLEND_RGBA_MULT)
                self.out.blit(glyph_s, (int(x_pos - glyph_s.get_width() * 0.5), int(m["y"] - glyph_s.get_height() * 0.5)))

        self._glow(self.out)

        # Vẽ HUD tông băng tuyết sau bước glow
        dyn_lines = [
            f"rotation {info['deg']:06.2f}°      lights {info['lights']:>2}      snowflakes {info['snowflakes']:>3}",
            f"letters {info['letters']:,}",
        ]
        n_lines = len(dyn_lines) + (1 if self._hint_surf else 0)
        gp = self.hud_gap
        for i, text in enumerate(dyn_lines):
            self.out.blit(self.small.render(text, True, HUD_DIM), (24, h - 18 - gp * (n_lines - i)))
        if self._hint_surf:
            self.out.blit(self._hint_surf, (24, h - 18 - gp))
        self.out.blit(self._sign_surf, (24, h - 18 - gp * (n_lines + 1) - gp // 3))
        clock_txt = self.small.render(f"{'●' if int(t * 2) % 2 == 0 else ' '} t {t:05.2f}s", True, HUD_ACCENT)
        self.out.blit(clock_txt, (w - 24 - clock_txt.get_width(), 18))
        return self.out
