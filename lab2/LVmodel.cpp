//g++ -O2 -std=c++17 LVmodel.cpp -o LVmodel

#include <iostream>
#include <fstream>
#include <string>
#include <iomanip>
#include <cmath>
#include <limits>
#include <algorithm>

using namespace std;

const double stepDt = 0.01;

// приближение производных
void derivatives(int mod,
                 double x, double y,
                 double a, double b, double c, double d,
                 double m, double h, double K,
                 double &dxdt, double &dydt, double &f)
{
    if (mod == 0) {
        f = b * x;  // потребление на одну особь
        dxdt = a * x - y * f;
        dydt = y * (d * x - c);
    }
    else if (mod == 1) {
        f = b * x;
        dxdt = x * (a * (1.0 - x / K) - b * y);
        dydt = y * (d * x - c);
    }
    else if (mod == 2) {
        f = m * x / (h + x); // h > 0 гарантировано
        double consumption = y * f;
        dxdt = a * x - consumption;
        dydt = d * consumption - c * y;
    }
    else {
        f = m * x / (h + x);
        double consumption = y * f;
        dxdt = a * x * (1.0 - x / K) - consumption;
        dydt = d * consumption - c * y;
    }
}

// Метод Рунге-Кутты 4 порядка, dt шаг
void RK4Step(int mod, double &x, double &y,
             double a, double b, double c, double d,
             double m, double h, double K, double dt)
{
    double dx1, dy1, f1;
    double dx2, dy2, f2;
    double dx3, dy3, f3;
    double dx4, dy4, f4;

    derivatives(mod, x, y, a, b, c, d, m, h, K, dx1, dy1, f1);
    derivatives(mod, x+0.5*dt*dx1, y+0.5*dt*dy1, a, b, c, d, m, h, K, dx2, dy2, f2);
    derivatives(mod, x+0.5*dt*dx2, y+0.5*dt*dy2, a, b, c, d, m, h, K, dx3, dy3, f3);
    derivatives(mod, x+dt*dx3, y+dt*dy3, a, b, c, d, m, h, K, dx4, dy4, f4);
    x += dt / 6.0 * (dx1 + 2.0*dx2 + 2.0*dx3 + dx4);
    y += dt / 6.0 * (dy1 + 2.0*dy2 + 2.0*dy3 + dy4);
}

// запись параметров в csv
void writeParamLine(ostream &os,
                    int mod, double x0, double y0,
                    double a, double b, double c, double d,
                    double m, double h, double K,
                    long long nSteps, long long outputStride)
{
    os << "# Parameters:"
       << " mod=" << mod
       << " x0=" << x0 << " y0=" << y0
       << " a=" << a << " b="  << b
       << " c=" << c << " d="  << d
       << " m=" << m << " h=" << h << " K=" << K
       << " nSteps=" << nSteps
       << " t_end=" << (double)nSteps * stepDt
       << " dt=" << stepDt
       << " outputStride=" << outputStride
       << " integrator=RK4_fixed_step"
       << "\n";
}

int main()
{
    int mod;
    cout << "Выберите модификацию модели:\n";
    cout << "0 - без модификаций (классическая Лотки-Вольтерры)\n";
    cout << "1 - учёт ёмкости среды K\n";
    cout << "2 - функциональный ответ Холлинга II типа\n";
    cout << "3 - модель Розенцвейга - Макартура\n";
    cout << "Ваш выбор: ";
    cin >> mod;
    while (cin.fail() || mod < 0 || mod > 3) {
        cin.clear();
        cin.ignore(numeric_limits<streamsize>::max(), '\n');
        cerr << "Ошибка: модификация должна быть целым числом от 0 до 3.\n";
        cout << "Ваш выбор: ";
        cin >> mod;
    }

    double x, y, a, b = 0.0, c, d, m = 0.0, h = 0.0;
    long long nSteps; // количество шагов; t_end = nSteps * stepDt
    long long outputStride; // через сколько шагов писать строку в CSV

    cout << "Введите начальное значение x (численность травоядных, x > 0): ";
    cin >> x;
    while (cin.fail() || x <= 0.0) {
        cin.clear();
        cin.ignore(numeric_limits<streamsize>::max(), '\n');
        cerr << "Ошибка: x должно быть > 0.\n";
        cout << "Повторите ввод x: ";
        cin >> x;
    }

    cout << "Введите начальное значение y (численность хищников, y > 0): ";
    cin >> y;
    while (cin.fail() || y <= 0.0) {
        cin.clear();
        cin.ignore(numeric_limits<streamsize>::max(), '\n');
        cerr << "Ошибка: y должно быть > 0.\n";
        cout << "Повторите ввод y: ";
        cin >> y;
    }

    cout << "Введите параметр a (коэффициент размножения травоядных, a > 0): ";
    cin >> a;
    while (cin.fail() || a <= 0.0) {
        cin.clear();
        cin.ignore(numeric_limits<streamsize>::max(), '\n');
        cerr << "Ошибка: a должно быть > 0.\n";
        cout << "Повторите ввод a: ";
        cin >> a;
    }

    if (mod == 0 || mod == 1) {
        cout << "Введите параметр b (коэффициент успешной охоты и съедения жертвы хищником, b > 0): ";
        cin >> b;
        while (cin.fail() || b <= 0.0) {
            cin.clear();
            cin.ignore(numeric_limits<streamsize>::max(), '\n');
            cerr << "Ошибка: b должно быть > 0.\n";
            cout << "Повторите ввод b: ";
            cin >> b;
        }
    }

    cout << "Введите параметр c (коэффициент смертности хищников, c > 0): ";
    cin >> c;
    while (cin.fail() || c <= 0.0) {
        cin.clear();
        cin.ignore(numeric_limits<streamsize>::max(), '\n');
        cerr << "Ошибка: c должно быть > 0.\n";
        cout << "Повторите ввод c: ";
        cin >> c;
    }

    cout << "Введите параметр d (коэффициент роста хищников, d > 0): ";
    cin >> d;
    while (cin.fail() || d <= 0.0) {
        cin.clear();
        cin.ignore(numeric_limits<streamsize>::max(), '\n');
        cerr << "Ошибка: d должно быть > 0.\n";
        cout << "Повторите ввод d: ";
        cin >> d;
    }

    cout << "Введите количество шагов интегрирования t (целое > 0, шаг dt="
         << stepDt << "): ";
    cin >> nSteps;
    while (cin.fail() || nSteps <= 0) {
        cin.clear();
        cin.ignore(numeric_limits<streamsize>::max(), '\n');
        cerr << "Ошибка: количество шагов должно быть целым числом > 0.\n";
        cout << "Повторите ввод: ";
        cin >> nSteps;
    }
	
    cout << "Введите шаг вывода в csv таблицу (через сколько шагов писать строку, целое > 0): ";
    cin >> outputStride;
    while (cin.fail() || outputStride <= 0) {
        cin.clear();
        cin.ignore(numeric_limits<streamsize>::max(), '\n');
        cerr << "Ошибка: шаг вывода должен быть целым числом > 0.\n";
        cout << "Повторите ввод: ";
        cin >> outputStride;
    }

    double K = 1.0;
    if (mod == 1 || mod == 3) {
        cout << "Введите K (ёмкость среды, K > 0): ";
        cin >> K;
        while (cin.fail() || K <= 0.0) {
            cin.clear();
            cin.ignore(numeric_limits<streamsize>::max(), '\n');
            cerr << "Ошибка: K должно быть > 0.\n";
            cout << "Повторите ввод K: ";
            cin >> K;
        }
    }

    if (mod == 2 || mod == 3) {
        cout << "Введите m (макс. скорость потребления, m > 0): ";
        cin >> m;
        while (cin.fail() || m <= 0.0) {
            cin.clear();
            cin.ignore(numeric_limits<streamsize>::max(), '\n');
            cerr << "Ошибка: m должно быть > 0.\n";
            cout << "Повторите ввод m: ";
            cin >> m;
        }

        cout << "Введите параметр h (насыщение хищника, h > 0): ";
        cin >> h;
        while (cin.fail() || h <= 0.0) {
            cin.clear();
            cin.ignore(numeric_limits<streamsize>::max(), '\n');
            cerr << "Ошибка: h должно быть > 0.\n";
            cout << "Повторите ввод h: ";
            cin >> h;
        }
    }

    double x0 = x, y0 = y;
    double t_end = (double)nSteps * stepDt;

    //---------------объединённый CSV для всех графиков-----------
    string base = "LVmodel" + to_string(mod);
    ofstream f(base + "_results.csv");

    if (!f) {
        cerr << "Ошибка: не удалось создать CSV-файл.\n";
        return 1;
    }

    writeParamLine(f, mod, x0, y0, a, b, c, d, m, h, K, nSteps, outputStride);
    f << "time;x_prey;y_predator;f_per_predator;total_consumption\n";
    f << setprecision(6);

    auto writeRow = [&](double t, double xc, double yc) {
        double dxdt, dydt, ff;
        derivatives(mod, xc, yc, a, b, c, d, m, h, K, dxdt, dydt, ff);
        f << t << ";" << xc << ";" << yc << ";" << ff << ";" << yc * ff << "\n";
    };

    // Начальные значения — всегда пишутся
    writeRow(0.0, x, y);

    //--------Мониторинг "взрыва" значений----------------
    double maxX = x, maxY = y;
    bool warned_blowup = false;
    const double BLOWUP_ABS = 1e10;

    double t = 0.0;
    bool stopped = false;
    long long totalSteps = 0;
    long long writtenRows = 1;

    for (long long step = 1; step <= nSteps; ++step) {
        double t_target = (double)step * stepDt;
        double dtEff = t_target - t;

        double xNew = x, yNew = y;
        RK4Step(mod, xNew, yNew, a, b, c, d, m, h, K, dtEff);
        ++totalSteps;

        // Защита от неположительных / NaN / Inf
        if (xNew <= 0.0 || yNew <= 0.0 ||
            !isfinite(xNew) || !isfinite(yNew)) {
            cerr << "\nОСТАНОВКА на t=" << t_target
                 << ": x=" << xNew << ", y=" << yNew
                 << " (отрицательные или NaN/Inf)\n";
            if (!isfinite(xNew)) xNew = 0.0;
            if (!isfinite(yNew)) yNew = 0.0;
            if (xNew < 0.0) xNew = 0.0;
            if (yNew < 0.0) yNew = 0.0;
            x = xNew;
            y = yNew;
            t = t_target;
            writeRow(t, x, y);
            ++writtenRows;
            stopped = true;
            break;
        }

        // Мониторинг "взрыва" значений (единичное предупреждение)
        if (!warned_blowup) {
            bool bad = false;
            string reason;

            if (xNew > BLOWUP_ABS || yNew > BLOWUP_ABS) {
                bad = true;
                reason = "значения > 1e10";
            }
            if ((mod == 1 || mod == 3) && xNew > 10.0 * K) {
                bad = true;
                reason = "x > 10*K (выше ёмкости среды)";
            }

            if (bad) {
                cerr << "\nПРЕДУПРЕЖДЕНИЕ на t=" << t_target
                     << ": " << reason
                     << " (x=" << xNew << ", y=" << yNew << ")\n";
                warned_blowup = true;
            }
        }

        x = xNew;
        y = yNew;
        t = t_target;

        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;

        // Запись в csv только на кратных шагах прореживания
        if ((step % outputStride) == 0) {
            writeRow(t, x, y);
            ++writtenRows;
        }
    }

    f.close();

    cout << "\nГотово. Создан файл: " << base << "_results.csv\n";

    cout << "\nСтатистика интегрирования:\n";
    cout << "  всего шагов RK4: " << totalSteps << "\n";
    cout << "  шаг интегрирования: " << stepDt << "\n";
    cout << "  шаг вывода в CSV: " << outputStride << "\n";
    cout << "  записано строк в CSV: " << writtenRows << "\n";
    cout << "  t_end = " << t_end << "\n";
    cout << "  max(x) = " << maxX << ", max(y) = " << maxY << "\n";

    if (stopped) {
        cout << "\nВНИМАНИЕ: интегрирование остановлено досрочно.\n";
    }
    return stopped ? 2 : 0;
}
