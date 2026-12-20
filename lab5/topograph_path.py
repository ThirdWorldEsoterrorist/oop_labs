import os
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from PIL import Image, ImageTk

#-------Загрузка Cython-модуля--------
try:
    from pathfinder import GeneticPathFinder, AnnealingPathFinder
except ImportError:
    try:
        import pyximport
        pyximport.install(
            setup_args={"include_dirs": np.get_include()},
            language_level=3,
            reload_support=False,
        )
        from pathfinder import GeneticPathFinder, AnnealingPathFinder
    except Exception as e:
        raise ImportError(
            "Не удалось загрузить Cython-модуль pathfinder.\n"
            "Установите Cython: pip install cython\n"
            "Соберите модуль: python setup.py build_ext --inplace\n"
            f"Ошибка: {e}"
        )

MAX_RENDER_PIXELS = 40_000_000


def image_to_height_map(img):
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32)
    H = hsv[..., 0]
    S = hsv[..., 1]
    V = hsv[..., 2]

    # 1) "Хроматическая" высота по оттенку, шкала 0..170:
    #    0   = зелёный
    #    85  = красный
    #    170 = синий (дальше уже белый через низкую насыщенность)
    alt = np.empty_like(H)

    # Зелёный -> жёлтый -> оранжевый -> красный (H: 85 -> 0)
    m_low = H <= 85.0
    alt[m_low] = 85.0 - H[m_low]

    # Красный -> маджента -> фиолетовый -> синий (H: 255 -> 170)
    m_high = H >= 170.0
    alt[m_high] = 85.0 + (255.0 - H[m_high])

    # Промежуточная зона (циан/синий, H: 85..170) — обычно артефакты сжатия/переходов
    m_mid = ~(m_low | m_high)
    alt[m_mid] = (H[m_mid] - 85.0) * (170.0 / 85.0)

    # 2) Переводим 0..170 в хроматическую высоту 0..230
    h_chrom = alt * (230.0 / 170.0)

    # 3) Белые вершины: низкая насыщенность -> высота стремится к 255.
    #    Множитель по V отсекает почти чёрные пиксели (если они вдруг есть),
    #    чтобы случайный чёрный шум не превратился в "снежную вершину".
    S_white = 90.0
    w = np.clip((S_white - S) / S_white, 0.0, 1.0)
    w *= np.clip(V / 60.0, 0.0, 1.0)

    height = h_chrom * (1.0 - w) + 255.0 * w

    return height.astype(np.float32)

# ------------само приложение-------------------------
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Поиск маршрута по топографической карте")

        self.pil_img = None
        self.height_map = None
        self.zoom = 1.0
        self.zoom_min = 0.25
        self.zoom_max = 5.0

        self.real_w_m = None
        self.real_h_m = None
        self.height_range_m = 500.0
        self.grid_visible = False

        self.start_point = None
        self.end_point = None
        self.route = None

        self.point_type = tk.StringVar(value="start")
        self.algorithm = tk.StringVar(value="genetic")

        self.tk_img = None
        self._render_size = None
        self._build_ui()

    def _build_ui(self):
        bar1 = ttk.Frame(self.root, padding=5)
        bar1.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(bar1, text="Алгоритм:").pack(side=tk.LEFT)
        ttk.Combobox(bar1, textvariable=self.algorithm,
                     values=("genetic", "annealing"),
                     state="readonly", width=12).pack(side=tk.LEFT, padx=5)
        ttk.Separator(bar1, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)

        ttk.Label(bar1, text="Точка:").pack(side=tk.LEFT)
        ttk.Radiobutton(bar1, text="Старт", variable=self.point_type,
                        value="start").pack(side=tk.LEFT)
        ttk.Radiobutton(bar1, text="Финиш", variable=self.point_type,
                        value="end").pack(side=tk.LEFT)
        ttk.Separator(bar1, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)

        ttk.Button(bar1, text="Загрузить карту", command=self._load_image).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar1, text="Найти маршрут", command=self._find_route).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar1, text="Сброс", command=self._reset).pack(side=tk.LEFT, padx=2)

        bar2 = ttk.Frame(self.root, padding=5)
        bar2.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(bar2, text="Реальные размеры (м):").pack(side=tk.LEFT)
        ttk.Label(bar2, text="Ширина:").pack(side=tk.LEFT, padx=(8, 2))
        self.w_entry = ttk.Entry(bar2, width=7); self.w_entry.insert(0, "500")
        self.w_entry.pack(side=tk.LEFT)
        ttk.Label(bar2, text="Высота:").pack(side=tk.LEFT, padx=(8, 2))
        self.h_entry = ttk.Entry(bar2, width=7); self.h_entry.insert(0, "500")
        self.h_entry.pack(side=tk.LEFT)
        ttk.Label(bar2, text="Диапазон высот:").pack(side=tk.LEFT, padx=(8, 2))
        self.hrange_entry = ttk.Entry(bar2, width=7); self.hrange_entry.insert(0, "500")
        self.hrange_entry.pack(side=tk.LEFT)
        ttk.Button(bar2, text="Применить", command=self._apply_dimensions).pack(side=tk.LEFT, padx=5)
        ttk.Separator(bar2, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)

        ttk.Label(bar2, text="Масштаб:").pack(side=tk.LEFT)
        ttk.Button(bar2, text="−", width=3,
                   command=lambda: self._set_zoom(self.zoom / 1.25)).pack(side=tk.LEFT)
        self.zoom_label = ttk.Label(bar2, text="100%", width=6, anchor=tk.CENTER)
        self.zoom_label.pack(side=tk.LEFT)
        ttk.Button(bar2, text="+", width=3,
                   command=lambda: self._set_zoom(self.zoom * 1.25)).pack(side=tk.LEFT)
        ttk.Button(bar2, text="Fit", width=4, command=self._zoom_fit).pack(side=tk.LEFT, padx=(5, 0))

        canvas_frame = ttk.Frame(self.root)
        canvas_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(canvas_frame, background="#dddddd", highlightthickness=0)
        self.hbar = ttk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.vbar = ttk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=self.hbar.set, yscrollcommand=self.vbar.set)
        self.hbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.vbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<MouseWheel>",
                         lambda e: self.canvas.yview_scroll(-e.delta // 120, "units"))
        self.canvas.bind("<Control-MouseWheel>", self._on_ctrl_wheel)

        self.status_var = tk.StringVar(
            value="Загрузите изображение высотной карты (зелёный–жёлтый–красный)."
        )
        ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN,
                  anchor=tk.W, padding=3).pack(side=tk.BOTTOM, fill=tk.X)

    def _on_ctrl_wheel(self, event):
        self._set_zoom(self.zoom * (1.1 if event.delta > 0 else 1 / 1.1))

    def _zoom_size(self):
        if self.pil_img is None:
            return 0, 0
        return (max(1, int(round(self.pil_img.width * self.zoom))),
                max(1, int(round(self.pil_img.height * self.zoom))))

    def _apply_zoom_cap(self):
        if self.pil_img is None:
            return
        zw, zh = self.pil_img.width * self.zoom, self.pil_img.height * self.zoom
        if zw * zh > MAX_RENDER_PIXELS:
            self.zoom *= (MAX_RENDER_PIXELS / (zw * zh)) ** 0.5
            self.status_var.set(
                f"Масштаб ограничен: {int(round(self.zoom * 100))}% "
                f"(лимит {MAX_RENDER_PIXELS // 1_000_000} Мпикс)."
            )

    def _set_zoom(self, new_zoom):
        new_zoom = max(self.zoom_min, min(self.zoom_max, new_zoom))
        if abs(new_zoom - self.zoom) < 1e-6:
            return
        self.zoom = new_zoom
        self._apply_zoom_cap()
        self.zoom_label.config(text=f"{int(round(self.zoom * 100))}%")
        self._redraw_image()
        self._redraw_overlay()

    def _zoom_fit(self):
        if self.pil_img is None:
            return
        self.root.update_idletasks()
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            return
        self._set_zoom(min(cw / self.pil_img.width, ch / self.pil_img.height))

    def _initial_fit(self):
        if self.pil_img is None:
            return
        self.root.update_idletasks()
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            self.root.after(100, self._initial_fit)
            return
        self._set_zoom(min(cw / self.pil_img.width, ch / self.pil_img.height, 1.0))

    def _load_image(self):
        path = filedialog.askopenfilename(
            title="Выберите изображение высотной карты",
            filetypes=[("Изображения", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff"),
                       ("Все файлы", "*.*")])
        if not path:
            return
        try:
            self.status_var.set("Загрузка изображения..."); self.root.update()
            self.pil_img = Image.open(path).convert("RGB")
            self.status_var.set("Расчёт карты высот..."); self.root.update()
            self.height_map = image_to_height_map(self.pil_img)
            self.start_point = self.end_point = self.route = None
            self._apply_zoom_cap()
            self._redraw_image()
            self._redraw_overlay()
            self.root.after(120, self._initial_fit)
            self.status_var.set(
                f"Загружено: {path} ({self.pil_img.width}×{self.pil_img.height} px)")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить изображение:\n{e}")

    def _apply_dimensions(self):
        try:
            w = float(self.w_entry.get().replace(",", "."))
            h = float(self.h_entry.get().replace(",", "."))
            hr = float(self.hrange_entry.get().replace(",", "."))
            if w <= 0 or h <= 0 or hr <= 0:
                raise ValueError("значения должны быть положительными")
        except ValueError as e:
            messagebox.showerror("Ошибка", f"Некорректные размеры: {e}")
            return
        self.real_w_m, self.real_h_m, self.height_range_m = w, h, hr
        self.grid_visible = True
        self._redraw_overlay()
        self.status_var.set(
            f"Размеры: {w:.0f}×{h:.0f} м, высоты 0–{hr:.0f} м. Сетка активна.")

    def _on_click(self, event):
        if self.pil_img is None:
            return
        ix = self.canvas.canvasx(event.x) / self.zoom
        iy = self.canvas.canvasy(event.y) / self.zoom
        if not (0 <= ix < self.pil_img.width and 0 <= iy < self.pil_img.height):
            return
        if self.point_type.get() == "start":
            self.start_point = (ix, iy)
            self.status_var.set(f"Старт: ({ix:.0f}, {iy:.0f}) px")
        else:
            self.end_point = (ix, iy)
            self.status_var.set(f"Финиш: ({ix:.0f}, {iy:.0f}) px")
        self._redraw_overlay()

    def _reset(self):
        self.start_point = self.end_point = self.route = None
        self._redraw_overlay()
        self.status_var.set("Точки и маршрут сброшены.")

    def _pixel_to_meter(self):
        if self.real_w_m and self.pil_img and self.pil_img.width > 0:
            return self.real_w_m / self.pil_img.width
        return 1.0

    def _find_route(self):
        if self.pil_img is None:
            messagebox.showwarning("Внимание", "Сначала загрузите изображение.")
            return
        if self.start_point is None or self.end_point is None:
            messagebox.showwarning("Внимание", "Выберите точки старта и финиша.")
            return
        self.status_var.set("Запуск алгоритма..."); self.root.update()
        algo = self.algorithm.get() # o algo community :skull: :skull: :skull:
        ptm = self._pixel_to_meter()
        try:
            if algo == "genetic":
                finder = GeneticPathFinder(
                    self.height_map, self.start_point, self.end_point,
                    pixel_to_meter=ptm, height_range_m=self.height_range_m)
            else:
                finder = AnnealingPathFinder(
                    self.height_map, self.start_point, self.end_point,
                    pixel_to_meter=ptm, height_range_m=self.height_range_m)
            path, energy = finder.run()
            self.route = path
            self._redraw_overlay()
            self.status_var.set(
                f"Маршрут ({algo}). Энергозатраты: {energy:.1f} ккал, "
                f"точек: {len(path)}")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка алгоритма:\n{e}")
            self.status_var.set("Ошибка")

    def _redraw_image(self):
        if self.pil_img is None:
            return
        zw, zh = self._zoom_size()
        resample = Image.NEAREST if self.zoom >= 1.0 else Image.BILINEAR
        resized = self.pil_img.resize((zw, zh), resample)
        self.tk_img = ImageTk.PhotoImage(resized)
        self.canvas.delete("bg")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_img, tags="bg")
        self.canvas.config(scrollregion=(0, 0, zw, zh))
        self.canvas.tag_lower("bg")
        self._render_size = (zw, zh)

    def _redraw_overlay(self):
        self.canvas.delete("overlay")
        if self._render_size is None:
            return
        zw, zh = self._render_size
        if self.grid_visible and self.real_w_m and self.real_h_m:
            self._draw_grid_canvas(zw, zh)
        if self.route and len(self.route) >= 2:
            coords = []
            for x, y in self.route:
                coords.extend((x * self.zoom, y * self.zoom))
            self.canvas.create_line(*coords, fill="blue", width=3,
                                    tags="overlay", capstyle=tk.ROUND,
                                    joinstyle=tk.ROUND)
        for pt, color in [(self.start_point, "#00ff00"), (self.end_point, "#ff0000")]:
            if pt is not None:
                x, y = pt[0] * self.zoom, pt[1] * self.zoom
                r = 6
                self.canvas.create_oval(x - r, y - r, x + r, y + r,
                                        fill=color, outline="black",
                                        width=1, tags="overlay")

    def _draw_grid_canvas(self, zw, zh):
        max_dim = max(self.real_w_m, self.real_h_m)
        step = self._nice_step(max_dim / 10.0)
        x_m = 0.0
        while x_m <= self.real_w_m + 1e-6:
            px = (x_m / self.real_w_m) * zw
            self.canvas.create_line(px, 0, px, zh, fill="#5a5a5a", tags="overlay")
            self.canvas.create_text(px + 3, zh - 10, text=f"{x_m:.0f}",
                                    anchor=tk.W, fill="black", tags="overlay")
            x_m += step
        y_m = 0.0
        while y_m <= self.real_h_m + 1e-6:
            py = zh - (y_m / self.real_h_m) * zh
            self.canvas.create_line(0, py, zw, py, fill="#5a5a5a", tags="overlay")
            self.canvas.create_text(3, py - 10, text=f"{y_m:.0f}",
                                    anchor=tk.W, fill="black", tags="overlay")
            y_m += step

    @staticmethod
    def _nice_step(raw):
        import math
        if raw <= 0:
            return 1.0
        mag = 10 ** math.floor(math.log10(raw))
        for m in (1, 2, 5, 10):
            if raw <= m * mag:
                return m * mag
        return 10 * mag


if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1200x800")
    App(root)
    root.mainloop()