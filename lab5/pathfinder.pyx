# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True

# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True

import numpy as np
cimport numpy as cnp
from libc.math cimport sqrt, exp, ceil, sin
import random
import math

cnp.import_array()


cdef class PathFinderBase:
    cdef public object height_map
    cdef float[:, ::1] hm
    cdef public int h, w
    cdef public tuple start, end
    cdef public float pixel_to_meter
    cdef public float height_range_m
    cdef public float height_scale
    cdef public double base_cost, up_linear, up_quad
    cdef public double down_relief_limit, down_relief_slope, down_brake
    cdef int _use_dense_energy

    def __init__(self, height_map, start, end,
                 float pixel_to_meter=1.0, float height_range_m=500.0):
        self.height_map = np.ascontiguousarray(height_map, dtype=np.float32)
        self.hm = self.height_map
        self.h = self.height_map.shape[0]
        self.w = self.height_map.shape[1]
        self.start = (float(start[0]), float(start[1]))
        self.end = (float(end[0]), float(end[1]))
        self.pixel_to_meter = pixel_to_meter
        self.height_range_m = height_range_m
        self.height_scale = height_range_m / 255.0
        self._use_dense_energy = 0

        self.base_cost = 0.05
        self.up_linear = 0.4
        self.up_quad = 1.5
        self.down_relief_limit = 0.10
        self.down_relief_slope = 3.0
        self.down_brake = 2.0

    cdef float _height_at_m(self, float x, float y) noexcept nogil:
        cdef int xi = <int>x
        cdef int yi = <int>y
        if xi < 0: xi = 0
        elif xi >= self.w: xi = self.w - 1
        if yi < 0: yi = 0
        elif yi >= self.h: yi = self.h - 1
        return self.hm[yi, xi] * self.height_scale

    cdef double _cost_per_path_meter(self, double grade) noexcept nogil:
        cdef double base = self.base_cost
        cdef double g
        if grade >= 0.0:
            return base + self.up_linear * grade + self.up_quad * grade * grade
        g = -grade
        if g <= self.down_relief_limit:
            return base * (1.0 - self.down_relief_slope * g)
        return (base * (1.0 - self.down_relief_slope * self.down_relief_limit)
                + base * self.down_brake * (g - self.down_relief_limit))

    cdef double _segment_energy(self, double dx_m, double dy_m, double dh_m) noexcept nogil:
        cdef double dist_h = sqrt(dx_m * dx_m + dy_m * dy_m)
        cdef double dist_path, grade
        if dist_h < 1e-9:
            return 0.0
        dist_path = sqrt(dist_h * dist_h + dh_m * dh_m)
        grade = dh_m / dist_h
        return self._cost_per_path_meter(grade) * dist_path

    cdef double _endpoint_energy(self, list path):
        cdef int n = len(path)
        cdef double total = 0.0
        cdef double x1, y1, x2, y2, dx_m, dy_m, dh_m, h1, h2
        cdef int i
        if n < 2:
            return 0.0
        for i in range(n - 1):
            x1, y1 = path[i]
            x2, y2 = path[i + 1]
            dx_m = (x2 - x1) * self.pixel_to_meter
            dy_m = (y2 - y1) * self.pixel_to_meter
            h1 = self._height_at_m(x1, y1)
            h2 = self._height_at_m(x2, y2)
            dh_m = h2 - h1
            total += self._segment_energy(dx_m, dy_m, dh_m)
        return total

    cdef double _dense_energy(self, list path):
        cdef int n = len(path)
        cdef double total = 0.0
        cdef double x1, y1, x2, y2, dx_px, dy_px
        cdef double dist_px, cx, cy, ch
        cdef double prev_x, prev_y, prev_h
        cdef double dx_m, dy_m, dh_m
        cdef int i, j, n_sub
        cdef double t
        cdef double step = 1.5

        if n < 2:
            return 0.0

        for i in range(n - 1):
            x1, y1 = path[i]
            x2, y2 = path[i + 1]
            dx_px = x2 - x1
            dy_px = y2 - y1
            dist_px = sqrt(dx_px * dx_px + dy_px * dy_px)
            if dist_px < 1e-6:
                continue
            n_sub = <int>ceil(dist_px / step)
            if n_sub < 1:
                n_sub = 1
            prev_x = x1
            prev_y = y1
            prev_h = self._height_at_m(x1, y1)
            for j in range(1, n_sub + 1):
                t = <double>j / n_sub
                cx = x1 + dx_px * t
                cy = y1 + dy_px * t
                ch = self._height_at_m(cx, cy)
                dx_m = (cx - prev_x) * self.pixel_to_meter
                dy_m = (cy - prev_y) * self.pixel_to_meter
                dh_m = ch - prev_h
                total += self._segment_energy(dx_m, dy_m, dh_m)
                prev_x = cx
                prev_y = cy
                prev_h = ch
        return total

    cdef double _path_energy_impl(self, list path):
        if self._use_dense_energy:
            return self._dense_energy(path)
        return self._endpoint_energy(path)

    cpdef double path_energy(self, list path):
        return self._path_energy_impl(path)

    cdef list _generate(self, int num, float smooth_amp, float noise_amp):
        """Прямая start->end + плавный низкочастотный изгиб + малый шум."""
        cdef float x1 = self.start[0]
        cdef float y1 = self.start[1]
        cdef float x2 = self.end[0]
        cdef float y2 = self.end[1]
        cdef float dx = x2 - x1
        cdef float dy = y2 - y1
        cdef float dist = sqrt(dx * dx + dy * dy)
        cdef float nx = 0.0, ny = 0.0
        cdef float ak[5]
        cdef float a1 = 0.0, a2 = 0.0, a3 = 0.0
        cdef float t, off, h, s
        cdef int idx, i
        cdef float x, y
        cdef list path

        if dist > 1e-6:
            nx = -dy / dist
            ny = dx / dist

        if smooth_amp > 0.0:
            a1 = random.uniform(-smooth_amp, smooth_amp)
            a2 = random.uniform(-smooth_amp, smooth_amp)
            a3 = random.uniform(-smooth_amp, smooth_amp)
        ak[0] = 0.0
        ak[1] = a1
        ak[2] = a2
        ak[3] = a3
        ak[4] = 0.0

        if num < 1:
            num = 1

        path = []
        for i in range(num + 1):
            t = <float>i / <float>num
            off = 0.0
            if smooth_amp > 0.0:
                s = t * 4.0
                idx = <int>s
                if idx > 3:
                    idx = 3
                s = s - idx
                if s < 0.0: s = 0.0
                elif s > 1.0: s = 1.0
                h = s * s * (3.0 - 2.0 * s)          # smoothstep
                off = ak[idx] + (ak[idx + 1] - ak[idx]) * h
            x = x1 + dx * t + nx * off
            y = y1 + dy * t + ny * off
            if 0 < i < num and noise_amp > 0.0:
                x += random.uniform(-noise_amp, noise_amp)
                y += random.uniform(-noise_amp, noise_amp)
            if x < 0.0: x = 0.0
            elif x >= self.w: x = self.w - 1.0
            if y < 0.0: y = 0.0
            elif y >= self.h: y = self.h - 1.0
            path.append((x, y))
        return path

    cpdef list random_path(self, n_points=None):
        cdef int num
        cdef float dx, dy, dist
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        if n_points is None:
            dist = sqrt(dx * dx + dy * dy)
            num = <int>(dist / 5.0)
            if num < 4:
                num = 4
        else:
            num = n_points - 1
        return self._generate(num, 0.0, 8.0)


cdef class GeneticPathFinder(PathFinderBase):
    cdef public int pop_size, generations, elite_size
    cdef public float mutation_rate

    def __init__(self, height_map, start, end,
                 float pixel_to_meter=1.0, float height_range_m=500.0,
                 int pop_size=60, int generations=120,
                 float mutation_rate=0.15, int elite_size=4):
        super().__init__(height_map, start, end, pixel_to_meter, height_range_m)
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.elite_size = elite_size
        # Плотная энергия: важно для широких плавных изгибов
        self._use_dense_energy = 1

    cpdef list random_path(self, n_points=None):
        cdef int num
        cdef float dx, dy, dist, smooth_amp
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        dist = sqrt(dx * dx + dy * dy)
        if n_points is None:
            num = <int>(dist / 5.0)
            if num < 4:
                num = 4
        else:
            num = n_points - 1
        smooth_amp = dist * 0.35
        if smooth_amp > 150.0:
            smooth_amp = 150.0
        return self._generate(num, smooth_amp, 2.0)

    cdef int _select_index(self, list energies):
        cdef int n = len(energies)
        cdef int best = random.randint(0, n - 1)
        cdef int cand, i
        for i in range(2):
            cand = random.randint(0, n - 1)
            if energies[cand] < energies[best]:
                best = cand
        return best

    cdef list _crossover(self, list p1, list p2):
        """Плавное переключение p1 -> p2 (smoothstep) без скачка на стыке."""
        cdef int n = len(p1)
        cdef int n2 = len(p2)
        cdef int cut, ww, i
        cdef float t, w2, x, y, ddx, ddy, cdist
        cdef list child

        if n2 < n:
            n = n2
        if n < 4:
            return p1[:]

        cut = random.randint(1, n - 2)
        ddx = p1[cut][0] - p2[cut][0]
        ddy = p1[cut][1] - p2[cut][1]
        cdist = sqrt(ddx * ddx + ddy * ddy)
        ww = <int>(cdist / 5.0)
        if ww < 4:
            ww = 4
        if ww > n // 4:
            ww = n // 4
        if ww < 1:
            ww = 1

        child = []
        for i in range(n):
            if i < cut - ww:
                x = p1[i][0]
                y = p1[i][1]
            elif i > cut + ww:
                x = p2[i][0]
                y = p2[i][1]
            else:
                t = <float>(i - (cut - ww)) / <float>(2 * ww)
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                w2 = t * t * (3.0 - 2.0 * t)
                x = (1.0 - w2) * p1[i][0] + w2 * p2[i][0]
                y = (1.0 - w2) * p1[i][1] + w2 * p2[i][1]
            child.append((x, y))

        child[0] = self.start
        child[n - 1] = self.end
        return child

    cdef list _mutate(self, list path):
        cdef list new_path = path[:]
        cdef int n = len(new_path)
        cdef int i, s, e, k
        cdef float x, y, amp, w, px, py, cdx, cdy, clen
        cdef float r = random.random()

        # 1) Когерентный плавный изгиб секции (bell-профиль)
        if r < 0.35 and n > 9:
            s = random.randint(1, n - 6)
            e = random.randint(s + 3, n - 2)
            if e > n - 2:
                e = n - 2
            cdx = new_path[e][0] - new_path[s][0]
            cdy = new_path[e][1] - new_path[s][1]
            clen = sqrt(cdx * cdx + cdy * cdy)
            if clen < 1e-6:
                clen = 1.0
            px = -cdy / clen
            py = cdx / clen
            amp = random.gauss(0.0, 15.0)
            if amp > 50.0:
                amp = 50.0
            elif amp < -50.0:
                amp = -50.0
            for k in range(s + 1, e):
                w = sin(3.141592653589793 * (k - s) / (e - s))
                x = new_path[k][0] + px * amp * w
                y = new_path[k][1] + py * amp * w
                if x < 0.0: x = 0.0
                elif x >= self.w: x = self.w - 1.0
                if y < 0.0: y = 0.0
                elif y >= self.h: y = self.h - 1.0
                new_path[k] = (x, y)

        # 2) Независимые малые сдвиги (тонкая подстройка)
        for i in range(1, n - 1):
            if random.random() < self.mutation_rate:
                x, y = new_path[i]
                x += random.uniform(-3.0, 3.0)
                y += random.uniform(-3.0, 3.0)
                if x < 0.0: x = 0.0
                elif x >= self.w: x = self.w - 1.0
                if y < 0.0: y = 0.0
                elif y >= self.h: y = self.h - 1.0
                new_path[i] = (x, y)

        # 3) Сглаживание: точка -> середина соседей (убирает зигзаг)
        if random.random() < 0.30 and n > 4:
            i = random.randint(1, n - 2)
            x = 0.5 * (new_path[i - 1][0] + new_path[i + 1][0])
            y = 0.5 * (new_path[i - 1][1] + new_path[i + 1][1])
            new_path[i] = (x, y)

        return new_path

    def run(self):
        cdef int pop_size = self.pop_size
        cdef int generations = self.generations
        cdef int elite = self.elite_size
        cdef int i, best_idx, p1_idx, p2_idx
        cdef list pop, new_pop, energies, order
        cdef double best_energy = float("inf")
        cdef list best_path = None

        pop = [self.random_path() for _ in range(pop_size)]

        for _ in range(generations):
            energies = [self._path_energy_impl(p) for p in pop]

            best_idx = 0
            for i in range(1, pop_size):
                if energies[i] < energies[best_idx]:
                    best_idx = i
            if energies[best_idx] < best_energy:
                best_energy = energies[best_idx]
                best_path = pop[best_idx][:]

            order = sorted(range(pop_size), key=lambda j: energies[j])
            new_pop = [pop[order[j]] for j in range(elite)]

            while len(new_pop) < pop_size:
                p1_idx = self._select_index(energies)
                p2_idx = self._select_index(energies)
                new_pop.append(self._mutate(
                    self._crossover(pop[p1_idx], pop[p2_idx])))

            pop = new_pop

        return best_path, best_energy


cdef class AnnealingPathFinder(PathFinderBase):
    cdef public double T_max, T_min
    cdef public int n_steps, min_points, max_points
    cdef public int n_restarts

    def __init__(self, height_map, start, end,
                 float pixel_to_meter=1.0, float height_range_m=500.0,
                 double T_max=50.0, double T_min=0.1,
                 int n_steps=6000, int min_points=30, int max_points=200,
                 int n_restarts=5):
        super().__init__(height_map, start, end, pixel_to_meter, height_range_m)
        self.T_max = T_max
        self.T_min = T_min
        self.n_steps = n_steps
        self.min_points = min_points
        self.max_points = max_points
        self.n_restarts = n_restarts
        self._use_dense_energy = 1

    cpdef list random_path(self, n_points=None):
        cdef int num, n_pts
        cdef float dx, dy, dist
        if n_points is None:
            dx = self.end[0] - self.start[0]
            dy = self.end[1] - self.start[1]
            dist = sqrt(dx * dx + dy * dy)
            n_pts = <int>(dist / 5.0) + 1
            if n_pts < self.min_points:
                n_pts = self.min_points
            if n_pts > 100:
                n_pts = 100
            num = n_pts - 1
        else:
            num = n_points - 1
        return self._generate(num, 0.0, 8.0)

    cdef list _propose(self, list path, double T):
        cdef list new_path = path[:]
        cdef double r = random.random()
        cdef double T_ratio
        cdef int idx, s, e, n, i, k, n_int
        cdef double sigma, x, y, dx, dy, t
        cdef double p1x, p1y, p2x, p2y, mx, my
        cdef double psx, psy, pex, pey, tk, xk, yk

        if self.T_max > 0:
            T_ratio = T / self.T_max
        else:
            T_ratio = 0.0
        n = len(new_path)

        if r < 0.40 and n > 3:
            idx = random.randint(1, n - 2)
            sigma = 2.0 + 8.0 * T_ratio
            x, y = new_path[idx]
            x += random.gauss(0, sigma)
            y += random.gauss(0, sigma)
            if x < 0: x = 0.0
            elif x >= self.w: x = self.w - 1.0
            if y < 0: y = 0.0
            elif y >= self.h: y = self.h - 1.0
            new_path[idx] = (x, y)

        elif r < 0.65 and n > 5:
            s = random.randint(1, n - 4)
            e = random.randint(s + 1, n - 2)
            sigma = 5.0 + 15.0 * T_ratio
            dx = random.gauss(0, sigma)
            dy = random.gauss(0, sigma)
            for i in range(s, e + 1):
                x, y = new_path[i]
                x += dx
                y += dy
                if x < 0: x = 0.0
                elif x >= self.w: x = self.w - 1.0
                if y < 0: y = 0.0
                elif y >= self.h: y = self.h - 1.0
                new_path[i] = (x, y)

        elif r < 0.73 and n < self.max_points:
            idx = random.randint(0, n - 2)
            p1x, p1y = new_path[idx]
            p2x, p2y = new_path[idx + 1]
            t = random.uniform(0.2, 0.8)
            mx = p1x + (p2x - p1x) * t + random.gauss(0, 3)
            my = p1y + (p2y - p1y) * t + random.gauss(0, 3)
            if mx < 0: mx = 0.0
            elif mx >= self.w: mx = self.w - 1.0
            if my < 0: my = 0.0
            elif my >= self.h: my = self.h - 1.0
            new_path.insert(idx + 1, (mx, my))

        elif r < 0.88 and n > 6:
            s = random.randint(1, n - 4)
            e = random.randint(s + 2, n - 2)
            psx, psy = new_path[s]
            pex, pey = new_path[e]
            n_int = e - s - 1
            for k in range(1, n_int + 1):
                tk = <double>k / (n_int + 1)
                xk = psx + (pex - psx) * tk
                yk = psy + (pey - psy) * tk
                new_path[s + k] = (xk, yk)

        elif n > self.min_points:
            idx = random.randint(1, n - 2)
            new_path.pop(idx)

        else:
            return None

        return new_path

    cdef tuple _run_once(self):
        cdef int n_steps = self.n_steps
        cdef int i
        cdef double T = self.T_max
        cdef double alpha
        cdef list path, cand, best_path
        cdef double cur_energy, cand_energy, best_energy, delta, accept_prob

        if self.T_max <= 0 or self.T_min <= 0 or self.T_min >= self.T_max:
            alpha = 0.9999
        else:
            alpha = (self.T_min / self.T_max) ** (1.0 / n_steps)

        path = self.random_path()
        cur_energy = self._path_energy_impl(path)
        best_path = path[:]
        best_energy = cur_energy

        for i in range(n_steps):
            cand = self._propose(path, T)
            if cand is None:
                T *= alpha
                continue
            cand_energy = self._path_energy_impl(cand)
            delta = cand_energy - cur_energy

            if delta < 0:
                path = cand
                cur_energy = cand_energy
                if cand_energy < best_energy:
                    best_path = cand[:]
                    best_energy = cand_energy
            else:
                if T > 0:
                    if delta / T < 700.0:
                        accept_prob = exp(-delta / T)
                    else:
                        accept_prob = 0.0
                    if random.random() < accept_prob:
                        path = cand
                        cur_energy = cand_energy
                        if cand_energy < best_energy:
                            best_path = cand[:]
                            best_energy = cand_energy
            T *= alpha

        return best_path, best_energy

    def run(self):
        cdef int r, n_restarts = self.n_restarts
        cdef list best_p = None
        cdef double best_e = float("inf")
        cdef list p
        cdef double e

        if n_restarts < 1:
            n_restarts = 1
        for r in range(n_restarts):
            p, e = self._run_once()
            if e < best_e:
                best_e = e
                best_p = p
        return best_p, best_e