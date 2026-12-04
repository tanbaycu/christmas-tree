"""Điểm khởi chạy chính của tác phẩm ASCII Snow Globe.

Chạy độc lập bằng lệnh:
    python snow_globe.py
hoặc từ thư mục cha:
    python SNOW-GLOBE/snow_globe.py

Phím điều khiển: Space (tạm dừng), R (chạy lại), S (lưu ảnh PNG), Esc (thoát).
"""

import sys
import time
from pathlib import Path

# Đảm bảo import nội bộ hoạt động đúng dù chạy từ bất kỳ thư mục làm việc nào
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import pygame

from config import CH, COLS, CW, FONT_PX, H, LOOP, ROWS, TITLE, W
from renderer import Renderer

__all__ = ["Renderer", "COLS", "ROWS", "CW", "CH", "FONT_PX", "LOOP", "TITLE", "main"]


def window_size(w=W, h=H):
    """Tự động thu nhỏ cửa sổ giữ nguyên tỉ lệ nếu màn hình nhỏ hơn 791x1040 px."""
    info = pygame.display.Info()
    scale = 1.0
    if info.current_w > 0 and info.current_h > 0:
        scale = min(1.0, 0.88 * info.current_h / h, 0.95 * info.current_w / w)
    return int(w * scale), int(h * scale)


def main():
    """Khởi tạo Pygame và chạy vòng lặp diễn hoạt 30 FPS."""
    pygame.init()
    try:
        size = window_size()
        window = pygame.display.set_mode(size)
        pygame.display.set_caption(TITLE)
        renderer = Renderer()
        clock = pygame.time.Clock()
        t, paused = 0.0, False
        screen = renderer.draw(t)

        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return 0
                if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    paused = not paused
                if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                    t = 0.0
                if event.type == pygame.KEYDOWN and event.key == pygame.K_s:
                    out_path = _HERE / f"snow_globe_{int(time.time())}.png"
                    pygame.image.save(screen, str(out_path))

            dt = clock.tick(30) / 1000.0
            if not paused:
                t += min(dt, 1.0 / 15.0)
                if t >= LOOP:
                    t -= LOOP
                screen = renderer.draw(t)

            frame_out = screen if size == (W, H) else pygame.transform.smoothscale(screen, size)
            window.blit(frame_out, (0, 0))
            pygame.display.flip()
    finally:
        pygame.quit()


if __name__ == "__main__":
    sys.exit(main())
