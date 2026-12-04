"""Khởi tạo hình học 3D dạng đám mây điểm (point cloud) cho Cây thông Giáng sinh.

Toàn bộ cấu trúc tĩnh (thân cây, 7 tầng tán lá thông, dây kim tuyến, quả châu,
bóng đèn dây, ngôi sao đỉnh 5 cánh và 5 hộp quà) được tạo một lần dưới dạng
numpy float32 và lưu sẵn trọng số ánh sáng hắt từ bóng đèn lên tán lá để tốc độ
render mỗi frame đạt trên 30 FPS ổn định.
"""

import numpy as np

from config import (
    BAUBLE_PALETTE,
    C,
    FLOOR_Y,
    FROST_TIP,
    GIFT_SPECS,
    GOLD,
    GOLD_BRIGHT,
    GOLDEN,
    LIGHT_PALETTE,
    N_BAUBLES,
    N_LIGHTS,
    N_TIERS,
    PART_BAUBLE_BASE,
    PART_FOLIAGE,
    PART_GARLAND,
    PART_GIFT_BASE,
    PART_LIGHT,
    PART_STAR,
    PART_TRUNK,
    PINE_DARK,
    PINE_MID,
    PINE_TIP,
    STAR_Y,
    T_BAUBLES,
    T_GARLAND,
    T_GIFTS,
    T_GROW,
    T_LIGHTS,
    T_STAR,
    TAU,
    TREE_BASE_R,
    TREE_BOT_Y,
    TREE_TOP_Y,
    TRUNK_COL,
    TRUNK_TOP_Y,
    WHITE,
)


def unit(v):
    """Chuẩn hóa vector (hoặc mảng vector) về độ dài đơn vị, tránh chia cho 0."""
    v = np.asarray(v, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def fib_sphere(n):
    """Phân bố đều n điểm trên mặt cầu đơn vị theo xoắn ốc Fibonacci."""
    i = np.arange(n, dtype=np.float32) + 0.5
    y = 1.0 - 2.0 * i / n
    r = np.sqrt(np.maximum(1.0 - y * y, 0.0))
    th = GOLDEN * i
    return np.stack([r * np.cos(th), y, r * np.sin(th)], axis=1)


def tree_envelope_radius(y):
    """Bán kính ngoài của tán cây tại độ cao y theo đường cong hơi phồng tự nhiên."""
    u = np.clip((y - TREE_BOT_Y) / (TREE_TOP_Y - TREE_BOT_Y), 0.0, 1.0)
    return TREE_BASE_R * (1.0 - u) ** 0.92 + 0.04 * (1.0 - u)


def _build_trunk():
    """Tạo hình trụ thân cây gỗ nâu sẫm ẩn dưới tầng tán thấp nhất."""
    th, yy = np.meshgrid(
        np.linspace(0.0, TAU, 36, endpoint=False, dtype=np.float32),
        np.linspace(FLOOR_Y, TRUNK_TOP_Y, 22, dtype=np.float32),
    )
    # Gốc hơi loe nhẹ để đứng vững trên mặt sàn
    rad = 0.105 + 0.03 * np.clip((TRUNK_TOP_Y - yy) / (TRUNK_TOP_Y - FLOOR_Y), 0.0, 1.0) ** 2
    p = np.stack([rad * np.cos(th), yy, rad * np.sin(th)], axis=-1).reshape(-1, 3)
    n = unit(np.stack([np.cos(th), np.zeros_like(th), np.sin(th)], axis=-1).reshape(-1, 3))
    m = len(p)
    appear = T_GROW[0] + (T_GROW[1] - T_GROW[0]) * 0.25 * np.clip(
        (p[:, 1] - FLOOR_Y) / (TRUNK_TOP_Y - FLOOR_Y), 0.0, 1.0
    )
    return dict(
        p=p,
        n=n,
        rgb=np.tile(TRUNK_COL, (m, 1)),
        part=np.full(m, PART_TRUNK, dtype=np.int32),
        appear=appear.astype(np.float32),
        pop=np.zeros(m, dtype=bool),
        centre=p.copy(),
        gloss=np.full(m, 0.15, dtype=np.float32),
        ao=np.full(m, 0.72, dtype=np.float32),
        glyph=np.full(m, -1, dtype=np.int32),
    )


def _build_foliage(rng):
    """Tạo 7 tầng tán lá thông phân lớp có độ rủ đầu cành và bóng đổ nội khối.

    Chọn phương pháp chia tầng tán rời (tiered whorls) thay vì một hình nón trơn
    để tạo đường viền răng cưa tự nhiên và độ sâu bóng tối dưới mỗi tầng lá.
    """
    P, N, RGB, PART, APP, AO = [], [], [], [], [], []
    tier_edges = np.linspace(TREE_BOT_Y, TREE_TOP_Y, N_TIERS + 1)

    for k in range(N_TIERS):
        y0 = float(tier_edges[k])
        # Các tầng chồng lấn nhẹ lên nhau để che kín lõi thân cây bên trong
        y1 = float(tier_edges[k + 1] + (0.09 if k < N_TIERS - 1 else 0.04))
        n_boughs = max(6, 15 - k)
        r_bot = float(tree_envelope_radius(y0)) * (1.06 if k == 0 else 1.02)
        r_top = float(tree_envelope_radius(y1)) * (0.48 if k < N_TIERS - 1 else 0.05)

        # Số lượng điểm tối ưu cân bằng giữa độ đặc mịn và tốc độ >45 FPS
        n_pts = int(2600 * (r_bot / TREE_BASE_R) ** 1.15) + 520
        # Lấy mẫu dày hơn ở rìa dưới và đầu cành để silhouette sắc nét
        s = rng.random(n_pts).astype(np.float32) ** 0.78
        th = rng.random(n_pts).astype(np.float32) * TAU
        phase = k * 0.47

        # Tạo thùy cành nhô ra và rủ xuống nhẹ ở mũi lá
        lobe = np.abs(np.cos(0.5 * n_boughs * (th + phase))) ** 0.75
        scallop = 0.80 + 0.24 * lobe
        r_surface = (r_top + (r_bot - r_top) * s) * scallop
        # Thêm độ dày khối 3D cho cụm kim thông để khi xoay không bị mỏng như tờ giấy
        depth_jitter = rng.uniform(0.84, 1.03, n_pts).astype(np.float32)
        r = r_surface * depth_jitter

        droop = -0.075 * (s ** 1.7) * (0.45 + 0.55 * lobe) * (1.0 - 0.55 * k / N_TIERS)
        y = y1 - (y1 - y0) * s + droop + rng.normal(0.0, 0.012, n_pts).astype(np.float32)

        x = r * np.cos(th)
        z = r * np.sin(th)
        pts = np.stack([x, y, z], axis=1)

        # Pháp tuyến hướng ra ngoài và hơi chếch lên (mô phỏng mặt trên cành hứng sáng)
        ny = 0.42 + 0.35 * (1.0 - s) + 0.15 * rng.normal(0.0, 0.2, n_pts).astype(np.float32)
        nrm = unit(np.stack([np.cos(th), ny, np.sin(th)], axis=1))

        # Tự che sáng (ambient occlusion): tối ở sâu bên trong & phần bị tầng trên đè lên
        ao = (0.46 + 0.42 * s + 0.22 * lobe) * np.clip(depth_jitter, 0.75, 1.05)
        ao = np.clip(ao, 0.35, 1.12).astype(np.float32)

        # Pha màu từ xanh đậm trong lõi ra xanh tươi ngoài mũi, lất phất sương tuyết nhẹ
        tip_mix = np.clip((s - 0.35) / 0.65, 0.0, 1.0) * lobe
        col = PINE_DARK + (PINE_MID - PINE_DARK) * np.clip(s * 1.15, 0.0, 1.0)[:, None]
        col = col + (PINE_TIP - col) * (tip_mix * 0.72)[:, None]
        frost = (tip_mix > 0.74) & (rng.random(n_pts) < 0.14)
        col[frost] = col[frost] * 0.55 + FROST_TIP * 0.45

        # Thời điểm mọc từ gốc lên đỉnh theo độ cao y
        u_h = np.clip((y - TREE_BOT_Y) / (TREE_TOP_Y - TREE_BOT_Y), 0.0, 1.0)
        appear = T_GROW[0] + (T_GROW[1] - T_GROW[0]) * (0.12 + 0.88 * u_h) + rng.uniform(-0.08, 0.08, n_pts)

        P.append(pts)
        N.append(nrm)
        RGB.append(col.astype(np.float32))
        PART.append(np.full(n_pts, PART_FOLIAGE, dtype=np.int32))
        APP.append(appear.astype(np.float32))
        AO.append(ao)

    p = np.concatenate(P)
    m = len(p)
    return dict(
        p=p,
        n=np.concatenate(N),
        rgb=np.concatenate(RGB),
        part=np.concatenate(PART),
        appear=np.concatenate(APP),
        pop=np.zeros(m, dtype=bool),
        centre=p.copy(),
        gloss=np.full(m, 0.22, dtype=np.float32),
        ao=np.concatenate(AO),
        glyph=np.full(m, -1, dtype=np.int32),
    )


def _build_garlands():
    """Tạo 2 dây kim tuyến vàng quấn xoắn ốc võng nhẹ ôm quanh tán thông."""
    P, N, APP = [], [], []
    turns = 3.6
    n_steps = 320
    u = np.linspace(0.03, 0.96, n_steps, dtype=np.float32)

    for strand in range(2):
        th = u * turns * TAU + strand * np.pi
        # Độ võng catenary nhẹ giữa các điểm treo trên cành
        sag = -0.028 * np.abs(np.sin(th * 3.0))
        y = TREE_TOP_Y - (TREE_TOP_Y - TREE_BOT_Y - 0.06) * u + sag
        r = tree_envelope_radius(y) * 1.045
        cx, cz = r * np.cos(th), r * np.sin(th)

        # Tạo sợi dày bằng vòng tròn 4 điểm quanh đường tâm dây kim tuyến
        ang = np.linspace(0.0, TAU, 4, endpoint=False, dtype=np.float32)
        rad_tube = 0.015
        out_x, out_z = np.cos(th)[:, None], np.sin(th)[:, None]
        px = cx[:, None] + rad_tube * np.cos(ang)[None, :] * out_x
        py = y[:, None] + rad_tube * np.sin(ang)[None, :]
        pz = cz[:, None] + rad_tube * np.cos(ang)[None, :] * out_z

        pts = np.stack([px, py, pz], axis=-1).reshape(-1, 3)
        nrm = unit(
            np.stack(
                [
                    np.cos(ang)[None, :] * out_x,
                    np.sin(ang)[None, :] + np.zeros_like(out_x),
                    np.cos(ang)[None, :] * out_z,
                ],
                axis=-1,
            ).reshape(-1, 3)
        )
        # Dây kim tuyến chạy vòng từ đỉnh xuống gốc trong giai đoạn T_GARLAND
        app = np.repeat(T_GARLAND[0] + (T_GARLAND[1] - T_GARLAND[0]) * u, len(ang))
        P.append(pts.astype(np.float32))
        N.append(nrm)
        APP.append(app.astype(np.float32))

    p = np.concatenate(P)
    m = len(p)
    # Pha xen màu vàng đậm và vàng sáng để dây kim tuyến lấp lánh ánh kim
    sparkle_mix = (np.arange(m) % 5 == 0).astype(np.float32)[:, None]
    rgb = GOLD * (1.0 - sparkle_mix) + GOLD_BRIGHT * sparkle_mix
    return dict(
        p=p,
        n=np.concatenate(N),
        rgb=rgb.astype(np.float32),
        part=np.full(m, PART_GARLAND, dtype=np.int32),
        appear=np.concatenate(APP),
        pop=np.zeros(m, dtype=bool),
        centre=p.copy(),
        gloss=np.full(m, 0.95, dtype=np.float32),
        ao=np.full(m, 1.05, dtype=np.float32),
        glyph=np.full(m, -1, dtype=np.int32),
    )


def _build_baubles(rng):
    """Tạo ~28 quả châu cầu 3D bóng loáng treo đều quanh đầu các tầng cành."""
    sphere = fib_sphere(120)
    P, N, RGB, PART, APP, CEN = [], [], [], [], [], []
    # Phân bố độ cao theo căn bậc hai để quả châu dày hơn ở phần tán dưới rộng hơn
    u = np.sqrt(np.linspace(0.08, 0.94, N_BAUBLES, dtype=np.float32))
    ys = TREE_TOP_Y - 0.14 - (TREE_TOP_Y - TREE_BOT_Y - 0.22) * u

    for idx in range(N_BAUBLES):
        y = float(ys[idx]) + float(rng.uniform(-0.025, 0.025))
        th = idx * GOLDEN * 1.35 + float(rng.uniform(-0.12, 0.12))
        rad_ball = float(rng.uniform(0.056, 0.076))
        r_pos = float(tree_envelope_radius(y)) * 1.01 + rad_ball * 0.28
        centre = np.array([r_pos * np.cos(th), y, r_pos * np.sin(th)], dtype=np.float32)

        pts = centre + sphere * rad_ball
        col = BAUBLE_PALETTE[idx % len(BAUBLE_PALETTE)]
        # Quả châu bật sáng dần từ dưới lên trên
        app = T_BAUBLES[0] + (T_BAUBLES[1] - T_BAUBLES[0]) * (1.0 - idx / max(N_BAUBLES - 1, 1))

        P.append(pts)
        N.append(sphere)
        RGB.append(np.tile(col, (len(sphere), 1)))
        PART.append(np.full(len(sphere), PART_BAUBLE_BASE + idx, dtype=np.int32))
        APP.append(np.full(len(sphere), app, dtype=np.float32))
        CEN.append(np.tile(centre, (len(sphere), 1)))

    p = np.concatenate(P)
    m = len(p)
    return dict(
        p=p,
        n=np.concatenate(N),
        rgb=np.concatenate(RGB).astype(np.float32),
        part=np.concatenate(PART),
        appear=np.concatenate(APP),
        pop=np.ones(m, dtype=bool),
        centre=np.concatenate(CEN),
        gloss=np.full(m, 1.35, dtype=np.float32),
        ao=np.full(m, 1.08, dtype=np.float32),
        glyph=np.full(m, -1, dtype=np.int32),
    )


def _build_top_star():
    """Tạo ngôi sao 5 cánh 3D dạng khối đa diện có sống nổi trước/sau trên đỉnh cây."""
    r_out, r_in, thick = 0.115, 0.046, 0.034
    ring_pts = []
    for i in range(10):
        # Đỉnh trên cùng chỉ thẳng lên trục +y (góc pi/2)
        ang = np.pi / 2.0 + i * TAU / 10.0
        r = r_out if i % 2 == 0 else r_in
        ring_pts.append(np.array([r * np.cos(ang), r * np.sin(ang), 0.0], dtype=np.float32))

    P, N = [], []
    # 20 tam giác cấu thành 2 mặt trước và sau của ngôi sao 5 cánh 3D
    grid_u, grid_v = np.meshgrid(
        np.linspace(0.0, 1.0, 10, dtype=np.float32),
        np.linspace(0.0, 1.0, 10, dtype=np.float32),
    )
    keep = (grid_u + grid_v) <= 1.001
    bu, bv = grid_u[keep], grid_v[keep]
    bw = 1.0 - bu - bv

    for side in (1.0, -1.0):
        apex = np.array([0.0, 0.0, side * thick], dtype=np.float32)
        for i in range(10):
            v1 = ring_pts[i]
            v2 = ring_pts[(i + 1) % 10]
            tri_p = bw[:, None] * apex + bu[:, None] * v1 + bv[:, None] * v2
            tri_n = np.cross(v1 - apex, v2 - apex) * side
            if tri_n[2] * side < 0:
                tri_n = -tri_n
            tri_n = unit(tri_n)
            P.append(tri_p)
            N.append(np.tile(tri_n, (len(tri_p), 1)))

    p = np.concatenate(P) + np.array([0.0, STAR_Y, 0.0], dtype=np.float32)
    m = len(p)
    centre = np.tile(np.array([0.0, STAR_Y, 0.0], dtype=np.float32), (m, 1))
    return dict(
        p=p.astype(np.float32),
        n=np.concatenate(N).astype(np.float32),
        rgb=np.tile(GOLD_BRIGHT, (m, 1)),
        part=np.full(m, PART_STAR, dtype=np.int32),
        appear=np.full(m, T_STAR - 0.15, dtype=np.float32),
        pop=np.ones(m, dtype=bool),
        centre=centre,
        gloss=np.full(m, 1.5, dtype=np.float32),
        ao=np.full(m, 1.25, dtype=np.float32),
        glyph=np.full(m, -1, dtype=np.int32),
    )


def _build_gifts():
    """Tạo 5 hộp quà 3D quanh gốc cây có dây ruy-băng chữ thập và nơ trên nắp."""
    P, N, RGB, PART, APP, CEN, GLOSS = [], [], [], [], [], [], []

    for idx, (cx, cz, wx, wy, wz, yaw_deg, box_rgb, rib_rgb) in enumerate(GIFT_SPECS):
        box_col = np.array(box_rgb, dtype=np.float32)
        rib_col = np.array(rib_rgb, dtype=np.float32)
        hx, hz = wx * 0.5, wz * 0.5
        rib_w = min(wx, wz) * 0.15

        loc_p, loc_n, loc_c, loc_g = [], [], [], []

        # 4 mặt đứng của hộp quà (mật độ cao hơn để mặt hộp đặc sắc nét)
        u_grid, v_grid = np.meshgrid(
            np.linspace(-1.0, 1.0, 20, dtype=np.float32),
            np.linspace(0.0, 1.0, 16, dtype=np.float32),
        )
        u_f, v_f = u_grid.ravel(), v_grid.ravel()
        y_f = v_f * wy
        for axis, sign in (("z", 1.0), ("z", -1.0), ("x", 1.0), ("x", -1.0)):
            if axis == "z":
                pts = np.stack([u_f * hx, y_f, np.full_like(u_f, sign * hz)], axis=1)
                nrm = np.tile([0.0, 0.0, sign], (len(u_f), 1))
                is_rib = (np.abs(u_f * hx) < rib_w) | (np.abs(y_f - wy * 0.55) < rib_w * 0.8)
            else:
                pts = np.stack([np.full_like(u_f, sign * hx), y_f, u_f * hz], axis=1)
                nrm = np.tile([sign, 0.0, 0.0], (len(u_f), 1))
                is_rib = (np.abs(u_f * hz) < rib_w) | (np.abs(y_f - wy * 0.55) < rib_w * 0.8)
            loc_p.append(pts)
            loc_n.append(nrm)
            loc_c.append(np.where(is_rib[:, None], rib_col, box_col))
            loc_g.append(np.where(is_rib, 0.9, 0.35))

        # Mặt nắp trên của hộp quà
        tx, tz = np.meshgrid(
            np.linspace(-hx, hx, 16, dtype=np.float32),
            np.linspace(-hz, hz, 16, dtype=np.float32),
        )
        tx_f, tz_f = tx.ravel(), tz.ravel()
        pts_top = np.stack([tx_f, np.full_like(tx_f, wy), tz_f], axis=1)
        is_rib_top = (np.abs(tx_f) < rib_w) | (np.abs(tz_f) < rib_w)
        loc_p.append(pts_top)
        loc_n.append(np.tile([0.0, 1.0, 0.0], (len(tx_f), 1)))
        loc_c.append(np.where(is_rib_top[:, None], rib_col, box_col))
        loc_g.append(np.where(is_rib_top, 0.9, 0.35))

        # Hai vòng nơ nổi nhẹ trên nắp hộp
        bu = np.linspace(0.0, TAU, 36, dtype=np.float32)
        for side in (-1.0, 1.0):
            bx = side * (0.012 + 0.042 * (1.0 - np.cos(bu)) * 0.5)
            by = wy + 0.01 + 0.038 * np.abs(np.sin(bu * 0.5))
            bz = 0.018 * np.sin(bu)
            bow_p = np.stack([bx, by, bz], axis=1)
            loc_p.append(bow_p)
            loc_n.append(np.tile([0.0, 0.85, 0.52], (len(bu), 1)))
            loc_c.append(np.tile(rib_col, (len(bu), 1)))
            loc_g.append(np.full(len(bu), 1.1, dtype=np.float32))

        lp = np.concatenate(loc_p).astype(np.float32)
        ln = unit(np.concatenate(loc_n))
        lc = np.concatenate(loc_c).astype(np.float32)
        lg = np.concatenate(loc_g).astype(np.float32)

        # Xoay hộp quà theo góc đặt riêng rồi tịnh tiến xuống mặt sàn FLOOR_Y
        yaw = np.radians(yaw_deg)
        c_y, s_y = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c_y, 0.0, s_y], [0.0, 1.0, 0.0], [-s_y, 0.0, c_y]], dtype=np.float32)
        centre = np.array([cx, FLOOR_Y + wy * 0.45, cz], dtype=np.float32)
        world_p = lp @ rot.T + np.array([cx, FLOOR_Y, cz], dtype=np.float32)
        world_n = ln @ rot.T

        app = T_GIFTS[0] + (T_GIFTS[1] - T_GIFTS[0]) * idx / max(len(GIFT_SPECS) - 1, 1)
        m = len(world_p)
        P.append(world_p)
        N.append(world_n)
        RGB.append(lc)
        PART.append(np.full(m, PART_GIFT_BASE + idx, dtype=np.int32))
        APP.append(np.full(m, app, dtype=np.float32))
        CEN.append(np.tile(centre, (m, 1)))
        GLOSS.append(lg)

    p = np.concatenate(P)
    m = len(p)
    return dict(
        p=p,
        n=np.concatenate(N),
        rgb=np.concatenate(RGB),
        part=np.concatenate(PART),
        appear=np.concatenate(APP),
        pop=np.ones(m, dtype=bool),
        centre=np.concatenate(CEN),
        gloss=np.concatenate(GLOSS),
        ao=np.full(m, 1.06, dtype=np.float32),
        glyph=np.full(m, -1, dtype=np.int32),
    )


def _build_fairy_lights(rng):
    """Tạo 170 bóng đèn dây phân bố đều trên bề mặt các tầng tán thông."""
    # Dùng phân bố căn bậc hai theo chiều cao để mật độ bóng đèn đều theo diện tích mặt nón
    u = np.sqrt(np.linspace(0.02, 0.99, N_LIGHTS, dtype=np.float32))
    y = TREE_TOP_Y - 0.05 - (TREE_TOP_Y - TREE_BOT_Y - 0.08) * u
    th = np.arange(N_LIGHTS, dtype=np.float32) * GOLDEN + rng.uniform(-0.18, 0.18, N_LIGHTS).astype(np.float32)
    r = tree_envelope_radius(y) * rng.uniform(0.95, 1.07, N_LIGHTS).astype(np.float32)
    pos = np.stack([r * np.cos(th), y, r * np.sin(th)], axis=1).astype(np.float32)

    # Phân bổ màu: ~58% vàng ấm/hổ phách/trắng ấm, ~42% đỏ/xanh/lam để giống đèn Giáng sinh ấm cúng
    probs = [0.34, 0.18, 0.18, 0.10, 0.10, 0.10]
    kinds = rng.choice(len(LIGHT_PALETTE), size=N_LIGHTS, p=probs)
    rgb = LIGHT_PALETTE[kinds].copy()
    # Bật sáng quét từ gốc lên đỉnh trong khoảng T_LIGHTS
    u_up = np.clip((y - TREE_BOT_Y) / (TREE_TOP_Y - TREE_BOT_Y), 0.0, 1.0)
    appear = (T_LIGHTS[0] + (T_LIGHTS[1] - T_LIGHTS[0]) * u_up).astype(np.float32)
    phase = rng.uniform(0.0, TAU, N_LIGHTS).astype(np.float32)
    rate = rng.uniform(1.8, 4.6, N_LIGHTS).astype(np.float32)

    return dict(pos=pos, rgb=rgb, appear=appear, phase=phase, rate=rate)


def _compute_foliage_light_links(foliage_pos, light_pos):
    """Tiền tính 2 bóng đèn gần nhất cho mỗi điểm lá để mô phỏng ánh sáng hắt ấm.

    Tính một lần lúc khởi tạo giúp tránh lặp khoảng cách O(N*M) mỗi frame;
    khi render chỉ cần nội suy mảng theo độ sáng tức thời của 2 đèn lân cận.
    """
    # Khoảng cách bình phương giữa từng điểm lá và toàn bộ 170 bóng đèn
    diff = foliage_pos[:, None, :] - light_pos[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    # Lấy 2 bóng đèn gần nhất bằng argpartition O(M)
    idx2 = np.argpartition(d2, 2, axis=1)[:, :2]
    row = np.arange(len(foliage_pos))[:, None]
    near_d2 = d2[row, idx2]
    # Bán kính hắt sáng ~0.16 đơn vị thế giới cho quầng ấm dịu trên tán lá xanh
    weights = np.exp(-near_d2 / (2.0 * 0.135 ** 2)).astype(np.float32)
    return idx2.astype(np.int32), weights


class TreeGeometry:
    """Kho dữ liệu hình học 3D của toàn bộ cảnh Cây thông Giáng sinh (build một lần)."""

    def __init__(self, seed=2026):
        rng = np.random.default_rng(seed)
        trunk = _build_trunk()
        foliage = _build_foliage(rng)
        garlands = _build_garlands()
        baubles = _build_baubles(rng)
        star = _build_top_star()
        gifts = _build_gifts()
        self.lights = _build_fairy_lights(rng)

        # Lưu lát cắt chỉ số của tán lá để áp dụng ánh sáng hắt từ bóng đèn theo thời gian thực
        self.foliage_start = len(trunk["p"])
        self.foliage_end = self.foliage_start + len(foliage["p"])
        self.light_idx, self.light_w = _compute_foliage_light_links(foliage["p"], self.lights["pos"])

        groups = [trunk, foliage, garlands, baubles, star, gifts]
        self.p = np.concatenate([g["p"] for g in groups]).astype(np.float32)
        self.n = np.concatenate([g["n"] for g in groups]).astype(np.float32)
        self.rgb = np.concatenate([g["rgb"] for g in groups]).astype(np.float32)
        self.part = np.concatenate([g["part"] for g in groups]).astype(np.int32)
        self.appear = np.concatenate([g["appear"] for g in groups]).astype(np.float32)
        self.pop = np.concatenate([g["pop"] for g in groups])
        self.centre = np.concatenate([g["centre"] for g in groups]).astype(np.float32)
        self.gloss = np.concatenate([g["gloss"] for g in groups]).astype(np.float32)
        self.ao = np.concatenate([g["ao"] for g in groups]).astype(np.float32)
        self.glyph = np.concatenate([g["glyph"] for g in groups]).astype(np.int32)

        # Chỉ số các điểm thuộc ngôi sao đỉnh để cộng hiệu ứng bừng sáng lúc T_STAR
        self.is_star = self.part == PART_STAR
        self.light_part = PART_LIGHT
        self.light_glyphs = np.array([C("*"), C("+"), C("o")], dtype=np.int32)
        self.star_tip = np.array([0.0, STAR_Y, 0.0], dtype=np.float32)


TREE_GEO = TreeGeometry()
