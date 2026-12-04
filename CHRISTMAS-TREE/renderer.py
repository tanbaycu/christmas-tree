"""Bộ render 3D point-cloud -> lưới ký tự ASCII + motion trail + double glow cho Christmas Tree."""

import numpy as np
import pygame

from config import (
    C,
    CH,
    COLS,
    CW,
    EYE_POS,
    FILL,
    FLASH,
    FONT_PX,
    GOLD,
    GOLD_BRIGHT,
    HINT,
    HUD_ACCENT,
    HUD_DIM,
    HUD_SIGN,
    MONO,
    N_BAUBLES,
    PART_STAR,
    ROWS,
    SIGN_TEXT,
    SPIN_SPEED,
    START_YAW,
    T_BAUBLES,
    T_LIGHTS,
    T_SPIN,
    T_STAR,
    TARGET,
    TRAIL,
    WARM_GLOW,
    WHITE,
    ZOOM,
)
from effects import TreeEffects, festive_message, message_px, smooth, starburst
from geometry import TREE_GEO, unit

# Khởi tạo hệ trục camera tĩnh một lần
_FWD = unit(TARGET - EYE_POS)
_RIGHT = unit(np.cross(_FWD, np.array([0.0, 1.0, 0.0], dtype=np.float32)))
_UP = np.cross(_RIGHT, _FWD)
BASIS = np.stack([_RIGHT, _UP, _FWD]).astype(np.float32)
EYE_CAM = (BASIS @ EYE_POS).astype(np.float32)
VIEW = unit(EYE_POS - TARGET)
KEY_LIGHT = unit(np.array([-0.48, 0.62, 0.62], dtype=np.float32))
HALF_VEC = unit(KEY_LIGHT + VIEW)

_HASH_CACHE = {}


def cell_hash(rows, cols):
    """Bảng băm tọa độ ô cố định giúp chọn ký tự lấp đầy tự nhiên, không tạo sọc lặp."""
    key = (rows, cols)
    if key not in _HASH_CACHE:
        r, c = np.mgrid[0:rows, 0:cols]
        _HASH_CACHE[key] = ((r * 7919 + c * 104729) % 9973).astype(np.int32)
    return _HASH_CACHE[key]


def outline_letter(gx, gy):
    """Chọn ký tự viền (| - _ / \\ +) theo vector hướng ra biên của 8 láng giềng."""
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
    """Góc xoay bàn xoay theo thời gian: đứng yên nhẹ khi mọc rồi tăng tốc mượt."""
    u = max(t - T_SPIN, 0.0)
    return START_YAW + SPIN_SPEED * (0.5 * u * u if u < 1.0 else u - 0.5)


def project_cam(cam, cols, rows, aspect):
    """Chiếu tọa độ không gian camera về tọa độ lưới (sx, sy) và độ sâu z."""
    z = cam[..., 2]
    zz = np.maximum(z, 0.25)
    sx = (0.5 + cam[..., 0] / zz * ZOOM * 0.5) * cols
    sy = (0.5 - cam[..., 1] / zz * ZOOM * 0.5 * aspect) * rows
    return sx, sy, z


def _rasterize_points(cam, lum, rgb, part, glyph, cols, rows, aspect, t):
    """Rasterize đám mây điểm 3D vào lưới ASCII bằng z-buffer và dò biên theo từng bộ phận."""
    if len(cam) == 0:
        return (
            np.zeros((rows, cols), dtype=np.int32),
            np.zeros((rows, cols, 3), dtype=np.float32),
            np.full((rows, cols), np.inf, dtype=np.float32),
            np.zeros((rows, cols), dtype=bool),
        )

    sx, sy, z = project_cam(cam, cols, rows, aspect)
    ok = np.flatnonzero((sx >= 0) & (sx < cols) & (sy >= 0) & (sy < rows) & (z > 0.3))
    # Sắp xếp xa -> gần để điểm gần camera nhất ghi đè thắng tại mỗi ô lưới
    order = ok[np.argsort(-z[ok])]
    gi = np.full((rows, cols), -1, dtype=np.int32)
    gi[sy[order].astype(np.int32), sx[order].astype(np.int32)] = order

    body = gi >= 0
    g = np.maximum(gi, 0)
    prt = np.where(body, part[g], -1)
    dep = np.where(body, z[g], np.inf)
    own = np.where(body, glyph[g], -1)
    solid = body & (own < 0)

    # Dò biên 8 láng giềng: kẻ viền khi tiếp giáp nền trống hoặc bộ phận khác xa hơn rõ rệt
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
            # Hộp quà và quả châu luôn tạo đường phân tách sắc với nền lá phía sau
            seam = other & ((prt >= 20) | (nb >= 20)) & (nz > dep + 0.015)
            out = solid & ((nb < 0) | (other & (nz > dep + 0.055)) | seam)
            gx += dx * out
            gy += dy * out
            if dx == 0 or dy == 0:
                edge |= out

    h = cell_hash(rows, cols)
    L = np.where(body, lum[g], 0.0)
    level = np.clip(((L - 0.32) * 3.8).astype(np.int32), 0, 3)
    inside = FILL[level, (h + (t * 4.0 + h % 11).astype(np.int32)) % 12]

    char = np.where(body, np.where(own >= 0, own, np.where(edge, outline_letter(gx, gy), inside)), 0)
    bright = np.where(
        own >= 0,
        L,
        np.where(edge, np.maximum(0.86, L), np.clip(0.42 + 0.58 * L / 0.92, 0.42, 1.18)),
    )
    col = np.where(body[..., None], rgb[g] * np.minimum(bright, 1.45)[..., None], 0.0)
    return char.astype(np.int32), col.astype(np.float32), dep.astype(np.float32), body


class Renderer:
    """Bộ render đầy đủ của ASCII Christmas Tree (tương thích interface chuẩn của dự án)."""

    def __init__(self, cols=COLS, rows=ROWS, cw=CW, ch=CH, font_px=FONT_PX, hud_px=15, hint=True):
        pygame.font.init()
        self.cols, self.rows, self.cw, self.ch = cols, rows, cw, ch
        self.w, self.h = cols * cw, rows * ch
        self.hint = hint
        self.last_t = None

        # Pre-bake bảng atlas 95 ký tự ASCII in được (32..126) để blit bằng NumPy cực nhanh
        font = pygame.font.SysFont(MONO, font_px, bold=True)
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
        # Cache các dòng chữ HUD cố định và glyph thông điệp trắng để tránh render font lặp mỗi frame
        self._sign_surf = self.small.render(SIGN_TEXT, True, HUD_SIGN)
        self._hint_surf = self.small.render(HINT, True, HUD_DIM) if hint else None
        self._msg_glyphs = {ch: self.big.render(ch, True, (255, 255, 255)) for ch in set("MERRY CHRISTMAS") if ch != " "}
        self.fx = TreeEffects()

    def _build_frame(self, t):
        """Tính toán toàn bộ lưới ký tự và màu sắc của cảnh tại thời điểm t."""
        cols, rows = self.cols, self.rows
        aspect = self.w / self.h
        cell_ratio = self.cw / self.ch
        geo = TREE_GEO

        yaw = yaw_at(t)
        cy, sy = np.cos(yaw), np.sin(yaw)
        rot = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        mat = BASIS @ rot

        # 1. Tính trạng thái bật sáng và nhấp nháy của 170 bóng đèn dây
        lt = geo.lights
        lt_on = smooth((t - lt["appear"]) / 0.35)
        lt_wave = 0.62 + 0.38 * np.sin(t * lt["rate"] + lt["phase"])
        # Hiệu ứng nhấp nháy đồng điệu theo từng nhịp ấm cúng sau khi toàn bộ đèn đã bật
        sparkle_boost = np.clip(np.sin(t * (lt["rate"] * 1.45) + lt["phase"] * 2.0), 0.0, 1.0) ** 8
        lt_power = (lt_on * (lt_wave + 0.65 * sparkle_boost)).astype(np.float32)
        n_lit = int((lt_on > 0.35).sum())

        # 2. Chiếu sáng khối 3D chính với backface culling (giữ biên -0.36 để tán lá dày không hở khe)
        toward = rot.T @ VIEW
        facing = (geo.n @ toward) > -0.36
        vis = np.flatnonzero((t >= geo.appear) & facing)
        age = t - geo.appear[vis]

        pos = geo.p[vis]
        # Hiệu ứng pop-in phồng nhẹ khi hộp quà, quả châu, ngôi sao mới bật lên
        pop_mask = geo.pop[vis] & (age < FLASH)
        if np.any(pop_mask):
            pos = pos.copy()
            ap = age[pop_mask]
            swell = smooth(ap / 0.22) * (1.0 + 0.28 * np.clip(1.0 - ap / FLASH, 0.0, 1.0) ** 2)
            pos[pop_mask] = geo.centre[vis][pop_mask] + (pos[pop_mask] - geo.centre[vis][pop_mask]) * swell[:, None]

        cam = pos @ mat.T - EYE_CAM
        n_world = geo.n[vis] @ rot.T
        diff = np.clip(n_world @ KEY_LIGHT, 0.0, 1.0)
        spec = np.clip(n_world @ HALF_VEC, 0.0, 1.0) ** 20
        lum = (0.48 + 0.48 * diff + geo.gloss[vis] * spec) * geo.ao[vis]
        rgb = geo.rgb[vis].copy()
        part = geo.part[vis]
        glyph = geo.glyph[vis].copy()

        # 3. Cộng ánh sáng ấm hắt từ bóng đèn lên các điểm tán lá thông (giải quyết hiệu ứng phát sáng từ trong tán)
        if n_lit > 0:
            is_fol = (vis >= geo.foliage_start) & (vis < geo.foliage_end)
            if np.any(is_fol):
                fol_local = vis[is_fol] - geo.foliage_start
                i0, i1 = geo.light_idx[fol_local, 0], geo.light_idx[fol_local, 1]
                w0, w1 = geo.light_w[fol_local, 0], geo.light_w[fol_local, 1]
                e0 = w0 * lt_power[i0]
                e1 = w1 * lt_power[i1]
                bounce_rgb = e0[:, None] * lt["rgb"][i0] + e1[:, None] * lt["rgb"][i1]
                bounce_e = np.clip(e0 + e1, 0.0, 1.1)
                rgb[is_fol] = np.clip(rgb[is_fol] + bounce_rgb * 0.58 + WARM_GLOW * (0.14 * bounce_e)[:, None], 0.0, 1.2)
                lum[is_fol] = lum[is_fol] + 0.42 * bounce_e

        # Ánh sáng rìa mọc cây và flash trắng lúc pop-in
        fresh_grow = (~geo.pop[vis]) & (age < 0.14)
        if np.any(fresh_grow):
            glyph[fresh_grow] = C("*")
            lum[fresh_grow] = 1.3
            rgb[fresh_grow] = WHITE
        if np.any(pop_mask):
            f_hot = np.clip(1.0 - age[pop_mask] / FLASH, 0.0, 1.0) ** 2
            rgb[pop_mask] = rgb[pop_mask] + (WHITE - rgb[pop_mask]) * (0.85 * f_hot)[:, None]
            lum[pop_mask] = lum[pop_mask] + 0.75 * f_hot

        # Ngôi sao đỉnh bừng sáng mạnh từ T_STAR trở đi
        star_flash = float(np.clip(1.0 - (t - T_STAR) / 0.85, 0.0, 1.0) ** 2) if t >= T_STAR else 0.0
        star_mask = part == PART_STAR
        if np.any(star_mask):
            star_glow = 0.25 + 0.75 * float(smooth((t - T_STAR + 0.15) / 0.35))
            lum[star_mask] = np.maximum(lum[star_mask], 1.15 * star_glow + 0.6 * star_flash)
            rgb[star_mask] = rgb[star_mask] + (WHITE - rgb[star_mask]) * (0.25 + 0.75 * star_flash)

        # 4. Gộp 170 bóng đèn dây vào chung hệ z-buffer để đèn phía sau cây tự bị tán lá che khuất
        lt_vis = np.flatnonzero(lt_on > 0.04)
        if len(lt_vis) > 0:
            lt_cam = lt["pos"][lt_vis] @ mat.T - EYE_CAM
            # Đẩy bóng đèn nhích về phía camera một chút để không bị điểm lá cùng tọa độ nuốt mất
            lt_cam[:, 2] -= 0.045
            p_v = lt_power[lt_vis]
            lt_flash = np.clip(1.0 - (t - lt["appear"][lt_vis]) / 0.45, 0.0, 1.0) ** 2
            lt_rgb = lt["rgb"][lt_vis] + (WHITE - lt["rgb"][lt_vis]) * np.clip(0.35 * p_v + 0.8 * lt_flash, 0.0, 1.0)[:, None]
            lt_lum = 0.72 + 0.72 * p_v + 0.55 * lt_flash
            lt_g = np.where((p_v > 0.92) | (lt_flash > 0.3), C("*"), np.where(p_v > 0.65, C("o"), C("+")))

            cam = np.concatenate([cam, lt_cam])
            lum = np.concatenate([lum, lt_lum])
            rgb = np.concatenate([rgb, lt_rgb])
            part = np.concatenate([part, np.full(len(lt_vis), geo.light_part, dtype=np.int32)])
            glyph = np.concatenate([glyph, lt_g.astype(np.int32)])

        # 5. Rasterize toàn bộ điểm 3D vào lưới ASCII
        char, col, dep, body = _rasterize_points(cam, lum, rgb, part, glyph, cols, rows, aspect, t)
        steady = body.copy()

        # 6. Nền bầu trời đêm: tuyết rơi và sao nhấp nháy
        self.fx.draw_snow_and_stars(char, col, steady, t)

        # 7. Các hiệu ứng hạt 3D (vòng ma thuật quanh gốc + tia lửa bung từ ngôi sao)
        def _splat_3d(points_pack):
            if points_pack is None:
                return
            pts, gs, cs, ks = points_pack
            pc = pts @ BASIS.T - EYE_CAM
            sx_, sy_, sz_ = project_cam(pc, cols, rows, aspect)
            ix, iy = np.floor(sx_).astype(np.int32), np.floor(sy_).astype(np.int32)
            valid = np.flatnonzero((ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows) & (sz_ > 0.3) & (ks > 0.05))
            valid = valid[sz_[valid] < dep[iy[valid], ix[valid]] + 0.05]
            if len(valid) == 0:
                return
            char[iy[valid], ix[valid]] = gs[valid]
            col[iy[valid], ix[valid]] = cs[valid] * ks[valid, None]
            steady[iy[valid], ix[valid]] = False

        _splat_3d(self.fx.magic_ring_points(t))
        _splat_3d(self.fx.star_sparks_points(t))

        # 8. Vẽ tia starburst 8 hướng nổi bật quanh ngôi sao đỉnh và 4 bóng đèn đang lóe sáng nhất
        if t >= T_STAR - 0.15:
            star_cam = (geo.star_tip[None] @ mat.T) - EYE_CAM
            sx_, sy_, _ = project_cam(star_cam, cols, rows, aspect)
            scx, scy = int(round(float(sx_[0]))), int(round(float(sy_[0])))
            power = 1.00 + 1.35 * star_flash
            reach = 8.0 + 7.5 * star_flash
            star_tint = GOLD_BRIGHT + (WHITE - GOLD_BRIGHT) * (0.35 + 0.65 * star_flash)
            starburst(char, col, scy, scx, reach, star_tint, power, cell_ratio, t)
            steady[max(0, scy - 2) : min(rows, scy + 3), max(0, scx - 3) : min(cols, scx + 4)] = False

        if t > T_LIGHTS[1] and len(lt_vis) > 0:
            lt_cam_only = lt["pos"][lt_vis] @ mat.T - EYE_CAM
            sx_, sy_, sz_ = project_cam(lt_cam_only, cols, rows, aspect)
            ix, iy = np.floor(sx_).astype(np.int32), np.floor(sy_).astype(np.int32)
            in_bounds = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
            front = np.zeros(len(lt_vis), dtype=bool)
            front[in_bounds] = sz_[in_bounds] <= dep[iy[in_bounds], ix[in_bounds]] + 0.12
            hot = np.flatnonzero(front & (lt_power[lt_vis] > 1.15))
            if len(hot) > 0:
                top_hot = hot[np.argsort(-lt_power[lt_vis[hot]])[:4]]
                for j in top_hot:
                    starburst(
                        char,
                        col,
                        int(iy[j]),
                        int(ix[j]),
                        2.5,
                        lt["rgb"][lt_vis[j]] * 0.5 + WHITE * 0.5,
                        0.72,
                        cell_ratio,
                        t,
                    )

        # 9. Dòng chữ MERRY CHRISTMAS ở dải trống phía dưới chân hộp quà
        msg = festive_message(char, col, t, self.cw, self.ch, row_y=int(rows * 0.822))
        info = {
            "deg": float(np.degrees(yaw) % 360.0),
            "lights": n_lit,
            "ornaments": N_BAUBLES if t >= T_BAUBLES[0] else 0,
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
        """Phát sáng 2 tầng gộp tại 1/6 và 1/12 rồi tái sử dụng buffer full-size.

        Giảm số pixel xử lý Gaussian blur ~2.25x so với 1/4 và tránh cấp phát
        Surface full-size mỗi frame, giữ nguyên hiệu ứng đèn LED mềm mại.
        """
        w, h = self.w, self.h
        gw, gh = w // 6, h // 6
        tight = self._blur(src, (gw, gh), 2)
        wide = self._blur(tight, (w // 12, h // 12), 2)
        tight.fill((int(255 * 0.76),) * 3, special_flags=pygame.BLEND_MULT)
        wide_up = pygame.transform.smoothscale(wide, (gw, gh))
        wide_up.fill((int(255 * 0.46),) * 3, special_flags=pygame.BLEND_MULT)
        tight.blit(wide_up, (0, 0), special_flags=pygame.BLEND_ADD)
        pygame.transform.smoothscale(tight, (w, h), self._glow_up)
        self.out.blit(self._glow_up, (0, 0), special_flags=pygame.BLEND_ADD)

    def _tinted(self, col, target):
        """Nhuộm màu cho bề mặt ký tự trắng theo ma trận màu (rows, cols, 3)."""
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

        # Blit đồng loạt toàn bộ lưới ký tự trắng từ glyph atlas
        grid_px = self.atlas[char].transpose(1, 3, 0, 2, 4).reshape(w, h, 3)
        pygame.surfarray.blit_array(self.art, grid_px)

        if self.last_t is None or t < self.last_t:
            self.trail.fill((0, 0, 0))
        self.last_t = t

        # Chỉ các hạt chuyển động nhanh (tuyết, tia lửa, sao lóe) để lại motion trail
        self.trail.fill((int(TRAIL * 255),) * 3, special_flags=pygame.BLEND_MULT)
        self.trail.blit(self._tinted(col * (~steady)[..., None], self.moving_s), (0, 0), special_flags=pygame.BLEND_MAX)

        self.out.fill((0, 0, 0))
        self.out.blit(self.trail, (0, 0))
        self.out.blit(self._tinted(col * steady[..., None], self.still_s), (0, 0), special_flags=pygame.BLEND_MAX)

        # Vẽ thông điệp Giáng sinh từ glyph đã cache trước glow để chữ có quầng sáng ấm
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

        # Vẽ HUD sau glow để chữ thông số luôn sắc nét
        dyn_lines = [
            f"rotation {info['deg']:06.2f}°      lights {info['lights']:>3}      ornaments {info['ornaments']:>2}",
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
