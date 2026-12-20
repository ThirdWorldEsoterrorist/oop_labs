//g++ -std=c++17 -O2 cache_random.cpp -o cache_random

#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <climits>

//---------------смена шага, границы брались с моих характеристик------------------------
// Границы посчитаны с учётом массива индексов:
int choose_step(int k) {
    const int b1 = 6826;
    const int b2 = 109226;
    const int b3 = 1048576;
    if (k < b1) return 1024;
    if (k < b2) return 15342;
    if (k < b3) return 93936;
    return 1048576;
}

int main() {
    int n, k_start;
    std::cout << "Введите n: ";
    if (!(std::cin >> n) || n <= 0) { std::cerr << "n > 0\n"; return 1; }
    std::cout << "Введите начальное k: ";
    if (!(std::cin >> k_start) || k_start < 1 || k_start > n) {
        std::cerr << "k in [1, n]\n"; return 1;
    }

    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<double> dist(0.0, 10.0);
    std::vector<double> arr(n);
    for (int i = 0; i < n; ++i) arr[i] = dist(rng);

    std::ofstream csv("result.csv");
    if (!csv) { std::cerr << "Не удалось открыть result.csv\n"; return 1; }
    csv.precision(10);
    csv << "k;avg_time_ns\n";

    std::vector<int> indices;
    indices.reserve(n);
    double sum_sink = 0.0;   // подавление оптимизаций

    int k = k_start;
    while (k <= n) {
        // 1) Расширяем indices до k
        int prev = static_cast<int>(indices.size());
        if (k > prev) {
            indices.resize(k);
            for (int i = prev; i < k; ++i) indices[i] = i;
        }
        // 2) Индексы перемешиваем
        for (int i = 0; i < k - 1; ++i) {
            std::uniform_int_distribution<int> d(i, k - 1);
            int j = d(rng);
            if (j != i) std::swap(indices[i], indices[j]);
        }
        // 3) Прогревочный проход (вне таймера)
        {
            double w = 0.0;
            for (int i = 0; i < k; ++i) w += arr[indices[i]];
            if (!std::isfinite(w)) w = 0.0;
            sum_sink += w;
        }
        // 4) 100 замеров, 8 независимых аккумуляторов
        long long total_ns = 0;
        for (int trial = 0; trial < 100; ++trial) {
            auto t0 = std::chrono::steady_clock::now();

            double a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
            int i = 0;
            for (; i + 7 < k; i += 8) {
                a0 += arr[indices[i  ]];
                a1 += arr[indices[i+1]];
                a2 += arr[indices[i+2]];
                a3 += arr[indices[i+3]];
                a4 += arr[indices[i+4]];
                a5 += arr[indices[i+5]];
                a6 += arr[indices[i+6]];
                a7 += arr[indices[i+7]];
            }
            for (; i < k; ++i) a0 += arr[indices[i]];
            double s = ((a0+a1)+(a2+a3)) + ((a4+a5)+(a6+a7));

            auto t1 = std::chrono::steady_clock::now();

            if (!std::isfinite(s)) s = 0.0;
            sum_sink += s;
            total_ns += std::chrono::duration_cast<
                            std::chrono::nanoseconds>(t1 - t0).count();
        }

        double avg_ns = total_ns / 100.0;
        csv << k << ";" << avg_ns << "\n";

        // Страховка sum_sink от неограниченного роста
        if (!std::isfinite(sum_sink) || std::abs(sum_sink) > 1e100)
            sum_sink = 0.0;

        // 5) Следующий k
        int step = choose_step(k);
        if (k + step > n) { if (k < n) k = n; else break; }
        else k += step;
    }

    csv.close();
    std::cout << "\nГотово. result.csv (контрольная сумма: " << sum_sink << ")\n";
    return 0;
}
