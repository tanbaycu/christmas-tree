"""Khởi tạo hình học 3D cho tiểu cảnh bên trong và chân đế của ASCII Snow Globe.

Gồm 5 khối chính:
1. Đế gỗ tiện tròn có chỉ đồng vàng và tấm bảng đồng phía trước.
2. Mặt tuyết hình chỏm cầu phủ đáy bên trong quả cầu có ánh vàng hắt từ cửa sổ.
3. Ngôi nhà gỗ mùa đông với mái dốc phủ tuyết dày, cửa sổ sáng ấm 4 mặt, cửa chính, ống khói gạch và dây đèn hiên.
4. Ba cây thông phủ tuyết đứng hai bên và phía sau nhà.
5. Vỏ kính cầu được render riêng bằng hình học giải tích ở renderer.py để nhìn xuyên thấu vào trong.
"""

import numpy as np

from config import (
    BRASS,
    CABIN_LOG_DARK,
    CABIN_WOOD,
    DOOR_RED,
    EAVE_LIGHT_COLORS,
    GLOBE_C,
    PART_CHIMNEY,
    PART_DOOR,
    PART_LIGHT,
    PART_PEDESTAL,
    PART_PINE_BASE,
    PART_PLAQUE,
    PART_ROOF,
    PART_SNOW,
    PART_WALL,
    PED_BOT_Y,
    PED_TOP_Y,
    PINE_DARK,
    PINE_GREEN,
    R_GLOBE,
    SNOW_SHADOW,
    SNOW_WHITE,
    SNOW_Y,
    STONE_CHIMNEY,
    T_BUILD,
    T_LIGHTS_ON,
    TAU,
    WHITE,
    WINDOW_FRAME,
    WINDOW_HOT,
    WINDOW_WARM,
    WOOD_DARK,
    WOOD_MID,
)


def unit(v):
    """Chuẩn hóa vector hoặc mảng vector về độ dài 1."""
    v = np.asarray(v, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _pedestal_profile(u):
    """Đường sinh bán kính của đế gỗ tiện tròn theo u từ 0 (cổ cầu) đến 1 (đáy đế)."""
    # Cổ thu gọn ôm lấy đáy cầu, phình nhẹ ở thân gỗ rồi mở bậc gờ ở đáy
    r = 0.54 + 0.14 * (u ** 0.72) + 0.04 * np.sin(u * np.pi)
    # Gờ chỉ nổi ở cổ trên và bậc chân đế dưới
    collar = 0.028 * np.exp(-((u - 0.09) / 0.048) ** 2)
    plinth = 0.048 * np.clip((u - 0.84) / 0.12, 0.0, 1.0)
    return r + collar + plinth


def _build_pedestal():
    """Tạo đế gỗ óc chó tiện tròn mật độ cao (không rỗ ô) có chỉ đồng vàng và bảng đồng."""
    u_vals = np.linspace(0.0, 1.0, 48, dtype=np.float32)
    th_vals = np.linspace(0.0, TAU, 210, endpoint=False, dtype=np.float32)
    uu, th = np.meshgrid(u_vals, th_vals, indexing="ij")

    y = PED_TOP_Y + (PED_BOT_Y - PED_TOP_Y) * uu
    r = _pedestal_profile(uu)
    # Pháp tuyến bề mặt tròn xoay hướng ra ngoài: (cos th, -dr/dy, sin th)
    dr_dy = np.gradient(r, axis=0) / np.minimum(np.gradient(y, axis=0), -1e-5)
    nx = np.cos(th)
    nz = np.sin(th)
    ny = -dr_dy
    nrm = unit(np.stack([nx, ny, nz], axis=-1).reshape(-1, 3))
    pts = np.stack([r * np.cos(th), y, r * np.sin(th)], axis=-1).reshape(-1, 3)

    u_f = uu.ravel()
    th_f = th.ravel()
    # Vân gỗ vòng ngang tự nhiên + 2 đường chỉ đồng ở cổ và chân đế
    grain = 0.5 + 0.5 * np.sin(u_f * 42.0 + 1.8 * np.sin(th_f * 3.0))
    wood = WOOD_DARK + (WOOD_MID - WOOD_DARK) * (0.40 + 0.60 * grain)[:, None]
    trim = (np.abs(u_f - 0.10) < 0.036) | (np.abs(u_f - 0.85) < 0.030)

    # Tấm bảng đồng khắc nhẹ ở mặt trước (th ~ pi/2 -> z > 0)
    ang_front = np.abs(np.arctan2(np.sin(th_f - np.pi * 0.5), np.cos(th_f - np.pi * 0.5)))
    plaque = (ang_front < 0.42) & (u_f > 0.28) & (u_f < 0.62)
    plaque_edge = plaque & ((ang_front > 0.36) | (u_f < 0.33) | (u_f > 0.57))
    inscribed = plaque & ~plaque_edge & (np.abs(u_f - 0.45) < 0.048) & ((np.floor(ang_front * 28.0) % 2) == 0)

    rgb = np.where((trim | plaque_edge | inscribed)[:, None], BRASS, wood)
    rgb = np.where((plaque & ~plaque_edge & ~inscribed)[:, None], WOOD_DARK * 0.78 + BRASS * 0.30, rgb)
    gloss = np.where(trim | plaque, 1.15, 0.42).astype(np.float32)
    # Dùng cùng PART_PEDESTAL cho bảng đồng để tránh kẻ viền thừa dày đặc làm rối chữ khắc
    part = np.full(len(pts), PART_PEDESTAL, dtype=np.int32)

    # Mọc từ đáy đế lên cổ cầu trong phần đầu của T_BUILD
    u_grow = np.clip((pts[:, 1] - PED_BOT_Y) / (PED_TOP_Y - PED_BOT_Y), 0.0, 1.0)
    appear = T_BUILD[0] + 0.95 * u_grow
    return dict(
        p=pts.astype(np.float32),
        n=nrm,
        rgb=rgb.astype(np.float32),
        part=part,
        appear=appear.astype(np.float32),
        gloss=gloss,
        emissive=np.zeros(len(pts), dtype=np.float32),
        glyph=np.full(len(pts), -1, dtype=np.int32),
    )


def _build_snow_ground(rng):
    """Tạo chỏm nền tuyết bên trong đáy quả cầu và lối đi trước cửa nhà."""
    # Bán kính mặt cắt hình cầu tại cao độ SNOW_Y
    dy = SNOW_Y - float(GLOBE_C[1])
    max_r = float(np.sqrt(max(R_GLOBE * R_GLOBE - dy * dy, 0.05))) - 0.025

    n_pts = 4200
    r = max_r * np.sqrt(rng.random(n_pts).astype(np.float32))
    th = rng.random(n_pts).astype(np.float32) * TAU
    x = r * np.cos(th)
    z = r * np.sin(th)
    # Gò tuyết hơi vồng nhẹ ở giữa và dốc xuống mượt ở sát thành cầu
    mound = 0.045 * (1.0 - (r / max_r) ** 2) + 0.015 * np.sin(x * 5.0) * np.cos(z * 4.0)
    y = SNOW_Y + mound

    # Phủ thêm lớp tuyết vòng dọc mặt cầu dưới để không hở kẽ giữa mặt tuyết và đế gỗ
    s_th, s_y = np.meshgrid(
        np.linspace(0.0, TAU, 130, endpoint=False, dtype=np.float32),
        np.linspace(PED_TOP_Y, SNOW_Y + 0.015, 16, dtype=np.float32),
    )
    sr = np.sqrt(np.maximum((R_GLOBE - 0.022) ** 2 - (s_y - float(GLOBE_C[1])) ** 2, 0.01))
    cap_p = np.stack([sr * np.cos(s_th), s_y, sr * np.sin(s_th)], axis=-1).reshape(-1, 3)
    cap_n = unit(cap_p - GLOBE_C)

    top_p = np.stack([x, y, z], axis=1)
    top_n = unit(np.stack([-0.12 * x, np.ones(n_pts, dtype=np.float32), -0.12 * z], axis=1))

    pts = np.concatenate([top_p, cap_p]).astype(np.float32)
    nrm = np.concatenate([top_n, cap_n]).astype(np.float32)

    # Tông tuyết trắng sáng nổi bật trên cổ đế gỗ tối màu
    edge_mix = np.clip(np.hypot(pts[:, 0], pts[:, 2]) / max_r, 0.0, 1.0) ** 1.6
    rgb = SNOW_WHITE + (SNOW_SHADOW - SNOW_WHITE) * (0.28 * edge_mix)[:, None]

    # Lưu độ mạnh vùng tuyết gần mặt tiền nhà để cộng ánh đèn cửa sổ khi đèn bật sáng
    front_yard = np.exp(-((pts[:, 0] / 0.34) ** 2 + ((pts[:, 2] - 0.42) / 0.22) ** 2)) * (pts[:, 1] > SNOW_Y - 0.02)
    appear = T_BUILD[0] + 0.85 + 0.55 * edge_mix
    return dict(
        p=pts,
        n=nrm,
        rgb=rgb.astype(np.float32),
        part=np.full(len(pts), PART_SNOW, dtype=np.int32),
        appear=appear.astype(np.float32),
        gloss=np.full(len(pts), 0.35, dtype=np.float32),
        emissive=np.zeros(len(pts), dtype=np.float32),
        glyph=np.full(len(pts), -1, dtype=np.int32),
        yard_spill=front_yard.astype(np.float32),
    )


def _sample_quad(p0, du, dv, nu, nv, normal):
    """Lấy mẫu đều một hình bình hành 3D theo lưới (nu x nv) kèm vector pháp tuyến."""
    u, v = np.meshgrid(
        np.linspace(0.0, 1.0, nu, dtype=np.float32),
        np.linspace(0.0, 1.0, nv, dtype=np.float32),
    )
    pts = p0 + u.ravel()[:, None] * du + v.ravel()[:, None] * dv
    nrm = np.tile(unit(normal), (len(pts), 1))
    return pts.astype(np.float32), nrm.astype(np.float32), u.ravel(), v.ravel()


def _build_cabin():
    """Tạo ngôi nhà gỗ mùa đông với cửa sổ sáng 4 mặt, mái tuyết dày, ống khói và dây đèn hiên."""
    hx, hz = 0.35, 0.24
    y0, y_eave, y_ridge = SNOW_Y + 0.01, 0.16, 0.50
    wall_h = y_eave - y0

    P, N, RGB, PART, EMISSIVE, GLOSS, GLYPH = [], [], [], [], [], [], []

    def push(pts, nrm, rgb, part, emissive=0.0, gloss=0.25, glyph=-1):
        m = len(pts)
        P.append(pts.astype(np.float32))
        N.append(nrm.astype(np.float32))
        RGB.append(np.broadcast_to(np.asarray(rgb, dtype=np.float32), (m, 3)).copy())
        PART.append(np.full(m, part, dtype=np.int32) if np.isscalar(part) else part.astype(np.int32))
        EMISSIVE.append(np.full(m, emissive, dtype=np.float32) if np.isscalar(emissive) else emissive.astype(np.float32))
        GLOSS.append(np.full(m, gloss, dtype=np.float32) if np.isscalar(gloss) else gloss.astype(np.float32))
        GLYPH.append(np.full(m, glyph, dtype=np.int32) if np.isscalar(glyph) else glyph.astype(np.int32))

    # 1. Tường mặt trước (z = +hz) và mặt sau (z = -hz) có gỗ ngang, cửa chính và 2 ô cửa sổ sáng ấm
    for side in (1.0, -1.0):
        pts, nrm, u, v = _sample_quad(
            np.array([-hx, y0, side * hz], dtype=np.float32),
            np.array([2.0 * hx, 0.0, 0.0], dtype=np.float32),
            np.array([0.0, wall_h, 0.0], dtype=np.float32),
            44,
            24,
            np.array([0.0, 0.0, side], dtype=np.float32),
        )
        # Vân gỗ ngang mô phỏng nhà gỗ cabin
        plank = (np.floor(v * 9.0) % 2) > 0.5
        col = np.where(plank[:, None], CABIN_WOOD, CABIN_LOG_DARK)
        em = np.zeros(len(u), dtype=np.float32)
        prt = np.full(len(u), PART_WALL, dtype=np.int32)

        # Hai ô cửa sổ đối xứng trái & phải (có chia đố cửa sổ chữ thập)
        for wx0, wx1 in ((0.12, 0.34), (0.66, 0.88)):
            win = (u > wx0) & (u < wx1) & (v > 0.28) & (v < 0.74)
            cx_w, cy_w = 0.5 * (wx0 + wx1), 0.51
            muntin = win & ((np.abs(u - cx_w) < 0.018) | (np.abs(v - cy_w) < 0.032))
            pane = win & ~muntin
            col[pane] = WINDOW_WARM
            # Tâm cửa sổ sáng rực hơn tạo chiều sâu ấm áp bên trong phòng
            center_glow = np.exp(-(((u - cx_w) / 0.09) ** 2 + ((v - cy_w) / 0.18) ** 2))
            col[pane] = WINDOW_WARM + (WINDOW_HOT - WINDOW_WARM) * (0.65 * center_glow[pane])[:, None]
            em[pane] = 1.0
            col[muntin] = WINDOW_FRAME

        # Cửa chính màu đỏ ấm + vòng nguyệt quế xanh ở mặt trước
        if side > 0:
            door = (u > 0.43) & (u < 0.57) & (v > 0.02) & (v < 0.68)
            col[door] = DOOR_RED
            prt[door] = PART_DOOR
            # Vòng nguyệt quế nhỏ trên cánh cửa
            wr = np.hypot((u - 0.50) * 2.0 * hx, (v - 0.46) * wall_h)
            wreath = (wr > 0.016) & (wr < 0.038)
            col[wreath] = PINE_GREEN
            # Ô kính nhỏ phía trên cánh cửa hắt sáng nhẹ
            top_win = (u > 0.455) & (u < 0.545) & (v > 0.53) & (v < 0.63)
            col[top_win] = WINDOW_WARM
            em[top_win] = 0.85

        push(pts, nrm, col, prt, emissive=em)

    # 2. Hai tường đầu hồi trái/phải (x = ±hx) gồm phần tường đứng và tam giác áp mái
    for side in (-1.0, 1.0):
        pts, nrm, u, v = _sample_quad(
            np.array([side * hx, y0, -hz], dtype=np.float32),
            np.array([0.0, 0.0, 2.0 * hz], dtype=np.float32),
            np.array([0.0, wall_h, 0.0], dtype=np.float32),
            30,
            22,
            np.array([side, 0.0, 0.0], dtype=np.float32),
        )
        plank = (np.floor(v * 9.0) % 2) > 0.5
        col = np.where(plank[:, None], CABIN_WOOD, CABIN_LOG_DARK)
        em = np.zeros(len(u), dtype=np.float32)
        # Cửa sổ lớn ở giữa tường hông
        win = (u > 0.30) & (u < 0.70) & (v > 0.28) & (v < 0.74)
        muntin = win & ((np.abs(u - 0.50) < 0.025) | (np.abs(v - 0.51) < 0.035))
        pane = win & ~muntin
        col[pane] = WINDOW_WARM
        em[pane] = 1.0
        col[muntin] = WINDOW_FRAME
        push(pts, nrm, col, PART_WALL, emissive=em)

        # Tam giác áp mái (gable) với một ô cửa sổ gác mái nhỏ phát sáng
        gu, gv = np.meshgrid(
            np.linspace(-1.0, 1.0, 24, dtype=np.float32),
            np.linspace(0.0, 1.0, 16, dtype=np.float32),
        )
        gu_f, gv_f = gu.ravel(), gv.ravel()
        keep = np.abs(gu_f) <= (1.0 - gv_f + 0.02)
        gu_f, gv_f = gu_f[keep], gv_f[keep]
        gp = np.stack(
            [
                np.full_like(gu_f, side * hx),
                y_eave + gv_f * (y_ridge - y_eave),
                gu_f * hz,
            ],
            axis=1,
        )
        gn = np.tile([side, 0.0, 0.0], (len(gp), 1))
        gcol = np.tile(CABIN_LOG_DARK * 0.6 + CABIN_WOOD * 0.4, (len(gp), 1))
        gem = np.zeros(len(gp), dtype=np.float32)
        attic = (np.abs(gu_f) < 0.24) & (gv_f > 0.22) & (gv_f < 0.58)
        gcol[attic] = WINDOW_HOT
        gem[attic] = 0.95
        push(gp, gn, gcol, PART_WALL, emissive=gem)

    # 3. Mái dốc phủ tuyết dày trắng muốt (có phần mái đua ra che hiên nhà)
    rx, rz = hx + 0.075, hz + 0.095
    y_overhang = y_eave - 0.045
    for side in (1.0, -1.0):
        # Mái trước (z: 0 -> +rz) và mái sau (z: 0 -> -rz)
        p0 = np.array([-rx, y_ridge, 0.0], dtype=np.float32)
        du = np.array([2.0 * rx, 0.0, 0.0], dtype=np.float32)
        dv = np.array([0.0, y_overhang - y_ridge, side * rz], dtype=np.float32)
        slope_n = np.array([0.0, rz, side * (y_ridge - y_overhang)], dtype=np.float32)
        pts, nrm, u, v = _sample_quad(p0, du, dv, 52, 26, slope_n)
        # Tạo lớp tuyết dày gợn nhẹ trên mái, gờ mái đậm sắc nét
        puff = 0.018 * np.sin(u * np.pi) * np.sin(v * np.pi)
        pts[:, 1] += puff
        roof_col = SNOW_WHITE * (0.94 + 0.06 * (1.0 - v))[:, None]
        push(pts, nrm, roof_col, PART_ROOF, gloss=0.55)

        # Diềm tuyết dày rủ ở mép hiên (eaves fascia)
        fp0 = np.array([-rx, y_overhang - 0.025, side * rz], dtype=np.float32)
        fdu = np.array([2.0 * rx, 0.0, 0.0], dtype=np.float32)
        fdv = np.array([0.0, 0.032, 0.0], dtype=np.float32)
        fpts, fnrm, _, _ = _sample_quad(fp0, fdu, fdv, 46, 4, np.array([0.0, 0.0, side], dtype=np.float32))
        push(fpts, fnrm, SNOW_WHITE, PART_ROOF, gloss=0.5)

    # 4. Ống khói gạch nhô lên từ sườn phải mái nhà + lớp tuyết trên miệng ống
    ch_x, ch_z = 0.21, -0.07
    ch_w, ch_y0, ch_y1 = 0.055, y_ridge - 0.14, y_ridge + 0.14
    for axis, sgn in (("z", 1.0), ("z", -1.0), ("x", 1.0), ("x", -1.0)):
        if axis == "z":
            p0 = np.array([ch_x - ch_w, ch_y0, ch_z + sgn * ch_w], dtype=np.float32)
            du = np.array([2.0 * ch_w, 0.0, 0.0], dtype=np.float32)
            n_v = np.array([0.0, 0.0, sgn], dtype=np.float32)
        else:
            p0 = np.array([ch_x + sgn * ch_w, ch_y0, ch_z - ch_w], dtype=np.float32)
            du = np.array([0.0, 0.0, 2.0 * ch_w], dtype=np.float32)
            n_v = np.array([sgn, 0.0, 0.0], dtype=np.float32)
        dv = np.array([0.0, ch_y1 - ch_y0, 0.0], dtype=np.float32)
        cpts, cnrm, _, cv = _sample_quad(p0, du, dv, 8, 12, n_v)
        ccol = np.where((cv > 0.86)[:, None], SNOW_WHITE, STONE_CHIMNEY)
        push(cpts, cnrm, ccol, PART_CHIMNEY, gloss=0.2)

    # 5. Dàn 20 bóng đèn Giáng sinh giăng dọc hai bên hiên mái trước và sau
    lx = np.linspace(-rx + 0.04, rx - 0.04, 10, dtype=np.float32)
    eave_pos, eave_col = [], []
    for side_idx, side in enumerate((1.0, -1.0)):
        for i, x_val in enumerate(lx):
            sag = -0.016 * abs(np.sin(i * 1.15))
            eave_pos.append([float(x_val), y_overhang - 0.032 + sag, side * (rz + 0.012)])
            eave_col.append(EAVE_LIGHT_COLORS[(i + side_idx * 2) % len(EAVE_LIGHT_COLORS)])

    all_p = np.concatenate(P)
    # Thời điểm dựng cabin từ chân tường lên đỉnh ống khói
    u_h = np.clip((all_p[:, 1] - y0) / (ch_y1 - y0), 0.0, 1.0)
    appear = T_BUILD[0] + 1.25 + 2.15 * u_h
    return (
        dict(
            p=all_p,
            n=np.concatenate(N),
            rgb=np.concatenate(RGB),
            part=np.concatenate(PART),
            appear=appear.astype(np.float32),
            gloss=np.concatenate(GLOSS),
            emissive=np.concatenate(EMISSIVE),
            glyph=np.concatenate(GLYPH),
        ),
        dict(
            pos=np.array(eave_pos, dtype=np.float32),
            rgb=np.array(eave_col, dtype=np.float32),
            appear=np.linspace(T_LIGHTS_ON[0], T_LIGHTS_ON[1] - 0.2, len(eave_pos), dtype=np.float32),
            phase=np.linspace(0.0, TAU * 2.0, len(eave_pos), dtype=np.float32),
        ),
        np.array([ch_x, ch_y1 + 0.02, ch_z], dtype=np.float32),
    )


def _build_pines(rng):
    """Tạo 3 cây thông phủ tuyết đứng hai bên và phía sau cabin bên trong quả cầu."""
    # (x, z, chiều cao, bán kính đáy) — nằm gọn trong bán kính R_GLOBE
    specs = [
        (-0.51, 0.04, 0.50, 0.165),
        (0.51, 0.02, 0.47, 0.158),
        (-0.25, -0.43, 0.38, 0.130),
    ]
    P, N, RGB, PART, APP = [], [], [], [], []
    for idx, (cx, cz, height, base_r) in enumerate(specs):
        n_tiers = 4
        edges = np.linspace(SNOW_Y + 0.02, SNOW_Y + 0.02 + height, n_tiers + 1)
        for k in range(n_tiers):
            y0 = float(edges[k])
            y1 = float(edges[k + 1] + (0.04 if k < n_tiers - 1 else 0.01))
            r_bot = base_r * (1.0 - 0.72 * k / n_tiers)
            r_top = base_r * (1.0 - 0.85 * (k + 1) / n_tiers) * 0.45
            n_pts = 480
            s = rng.random(n_pts).astype(np.float32) ** 0.75
            th = rng.random(n_pts).astype(np.float32) * TAU
            scallop = 0.84 + 0.18 * np.abs(np.cos(4.0 * th + k)) ** 0.7
            rad = (r_top + (r_bot - r_top) * s) * scallop
            y = y1 - (y1 - y0) * s - 0.025 * (s ** 1.5)
            x = cx + rad * np.cos(th)
            z = cz + rad * np.sin(th)
            pts = np.stack([x, y, z], axis=1)

            # Kiểm tra kẹp an toàn bên trong vỏ cầu thủy tinh
            dist_c = np.linalg.norm(pts - GLOBE_C, axis=1)
            inside = dist_c < (R_GLOBE - 0.055)
            pts = pts[inside]
            s_in, th_in = s[inside], th[inside]

            nrm = unit(np.stack([np.cos(th_in), np.full_like(th_in, 0.55), np.sin(th_in)], axis=1))
            # Tuyết đọng trắng trên rìa tán hứng trời
            snowy = (s_in < 0.36) | ((s_in > 0.78) & (rng.random(len(pts)) < 0.32))
            base_g = PINE_DARK + (PINE_GREEN - PINE_DARK) * np.clip(s_in * 1.1, 0.0, 1.0)[:, None]
            col = np.where(snowy[:, None], SNOW_WHITE, base_g)
            app = T_BUILD[0] + 1.45 + 1.55 * np.clip((pts[:, 1] - SNOW_Y) / height, 0.0, 1.0)

            P.append(pts.astype(np.float32))
            N.append(nrm)
            RGB.append(col.astype(np.float32))
            PART.append(np.full(len(pts), PART_PINE_BASE + idx, dtype=np.int32))
            APP.append(app.astype(np.float32))

    p = np.concatenate(P)
    m = len(p)
    return dict(
        p=p,
        n=np.concatenate(N),
        rgb=np.concatenate(RGB),
        part=np.concatenate(PART),
        appear=np.concatenate(APP),
        gloss=np.full(m, 0.28, dtype=np.float32),
        emissive=np.zeros(m, dtype=np.float32),
        glyph=np.full(m, -1, dtype=np.int32),
    )


class SnowGlobeGeometry:
    """Kho dữ liệu hình học 3D của toàn bộ Snow Globe (tính một lần khi khởi chạy)."""

    def __init__(self, seed=2026):
        rng = np.random.default_rng(seed)
        ped = _build_pedestal()
        snow = _build_snow_ground(rng)
        cabin, self.eave_lights, self.chimney_top = _build_cabin()
        pines = _build_pines(rng)

        self.snow_start = len(ped["p"])
        self.snow_end = self.snow_start + len(snow["p"])
        self.yard_spill = snow["yard_spill"]

        groups = [ped, snow, cabin, pines]
        self.p = np.concatenate([g["p"] for g in groups]).astype(np.float32)
        self.n = np.concatenate([g["n"] for g in groups]).astype(np.float32)
        self.rgb = np.concatenate([g["rgb"] for g in groups]).astype(np.float32)
        self.part = np.concatenate([g["part"] for g in groups]).astype(np.int32)
        self.appear = np.concatenate([g["appear"] for g in groups]).astype(np.float32)
        self.gloss = np.concatenate([g["gloss"] for g in groups]).astype(np.float32)
        self.emissive = np.concatenate([g["emissive"] for g in groups]).astype(np.float32)
        self.glyph = np.concatenate([g["glyph"] for g in groups]).astype(np.int32)
        self.light_part = PART_LIGHT


GLOBE_GEO = SnowGlobeGeometry()
