//g++ -std=c++17 -O2 drone_delivery.cpp -o drone_delivery

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <set>
#include <algorithm>
#include <iomanip>
#include <chrono>

using namespace std;

enum DroneState {IDLE, CHARGING, DELIVERING}; // состояния дрона
//----------------------------Классы--------------------------------------
class Point {
public:
    int x, y;
    Point() : x(0), y(0) {} //по умолчанию
    Point(int x_, int y_) : x(x_), y(y_) {} //по неумолчанию
	//манхэттен. расстояние
    int manhattan(const Point& o) const { return abs(x - o.x) + abs(y - o.y); } 
};

class Order {
public:
    int id;
    Point dest;
    double gen_time, start_time, end_time, profit;
    bool delivered;
    Order(int id_, Point d_, double gt_) : id(id_), dest(d_), gen_time(gt_),
        start_time(-1), end_time(-1), profit(0), delivered(false) {}
};

class Drone {
public:
    int id;
    double charge, max_charge;
    DroneState state;
    double charge_time_remain;
    vector<int> trip;
    double trip_distance;
    int current_leg;
    double leg_remain;
    Drone(int id_, double B_) : id(id_), charge(B_), max_charge(B_), state(IDLE),
        charge_time_remain(0), trip_distance(0), current_leg(0), leg_remain(0) {}
};

//глобальные переменные
Point depot;
double V, B, R;
int N;
mt19937 rng(2024);

//------------------------------вспомог. функции--------------------------------------
//Полная длина закрытого тура
double tourDistance(const vector<Order>& orders, const vector<int>& route) {
    if (route.empty()) return 0.;
    double d = (double)depot.manhattan(orders[route[0]].dest);
    for (size_t i = 1; i < route.size(); i++)
        d += (double)orders[route[i-1]].dest.manhattan(orders[route[i]].dest);
    d += (double)orders[route.back()].dest.manhattan(depot);
    return d;
}

//2-opt решение для тура. Раз уж у нас более продвинутая версия коммивояжера
bool twoOptImprove(const vector<Order>& orders, vector<int>& route) {
    int n = (int)route.size();
    if (n < 2) return false;
    bool any = false, improve = true;
    while (improve) {
        improve = false;
        for (int i = 0; i < n - 1; i++) {
            for (int j = i + 1; j < n; j++) {
                Point a = (i == 0) ? depot : orders[route[i-1]].dest;
                Point b = orders[route[i]].dest;
                Point c = orders[route[j]].dest;
                Point d = (j == n-1) ? depot : orders[route[j+1]].dest;
                if (a.manhattan(c) + b.manhattan(d) < a.manhattan(b) + c.manhattan(d)) {
                    reverse(route.begin() + i, route.begin() + j + 1);
                    improve = true;
                    any = true;
                }
            }
        }
    }
    return any;
}

// VNS
void vnsImprove(const vector<Order>& orders, vector<int>& route, double maxDist) {
    if (route.size() < 2) return;
    double best_dist = tourDistance(orders, route);
    vector<int> best_route = route;

    // Стартовый 2-opt
    vector<int> cand = best_route;
    twoOptImprove(orders, cand);
    double d0 = tourDistance(orders, cand);
    if (d0 < best_dist - 1e-9 && d0 <= maxDist + 1e-9) {
        best_dist = d0;
        best_route = cand;
    }

    int max_iter = 30;
    for (int iter = 0; iter < max_iter; iter++) {
        cand = best_route;
        int sz = (int)cand.size();
        if (sz < 2) break;
        int k = 1 + (iter % 3);
        for (int s = 0; s < k; s++) {
            int i = (int)(rng() % sz);
            int j = (int)(rng() % sz);
            swap(cand[i], cand[j]);
        }
        twoOptImprove(orders, cand);

        bool opt_improved = true;
        while (opt_improved) {
            opt_improved = false;
            int nn = (int)cand.size();
            double curd = tourDistance(orders, cand);
            for (int i = 0; i < nn && !opt_improved; i++) {
                for (int j = 0; j < nn && !opt_improved; j++) {
                    if (i == j) continue;
                    vector<int> tmp = cand;
                    int el = tmp[i];
                    tmp.erase(tmp.begin() + i);
                    tmp.insert(tmp.begin() + j, el);
                    double td = tourDistance(orders, tmp);
                    if (td < curd - 1e-9 && td <= maxDist + 1e-9) {
                        cand = tmp;
                        opt_improved = true;
                    }
                }
            }
        }
        double cd = tourDistance(orders, cand);
        if (cd < best_dist - 1e-9 && cd <= maxDist + 1e-9) {
            best_dist = cd;
            best_route = cand;
        }
    }
    route = best_route;
}

// жадный алгоритм: самые лучшие заказы - самые первые
// Кто менее выгоден для доставки - с большей вероятностью останется на обочине
// бизнес, ничего личного
vector<int> greedySelect(const vector<Order>& orders, const vector<int>& queue,
                         int N, double maxDist) {
    vector<pair<double, int>> sorted;
    for (int oid : queue) {
        double dd = 2.0 * depot.manhattan(orders[oid].dest);
        if (dd > maxDist + 1e-9) continue;
        sorted.push_back({dd < 1e-9 ? 1e18 : 20.0 / dd, oid});
    }
    sort(sorted.begin(), sorted.end(),
         [](const auto& a, const auto& b) { return a.first > b.first; });

    vector<int> trip;
    double cur_profit = 0.0;
    const double INF = 1e18;
    for (auto& pr : sorted) {
        if ((int)trip.size() >= N) break;
        int oid = pr.second;
        int best_pos = -1;
        double best_tour = INF;
        for (int pos = 0; pos <= (int)trip.size(); pos++) {
            vector<int> cand = trip;
            cand.insert(cand.begin() + pos, oid);
            double d = tourDistance(orders, cand);
            if (d <= maxDist + 1e-9 && d < best_tour) {
                best_tour = d;
                best_pos = pos;
            }
        }
        if (best_pos >= 0) {
            double new_profit = 20.0 * (trip.size() + 1) - best_tour;
            if (new_profit > cur_profit + 1e-9) {
                trip.insert(trip.begin() + best_pos, oid);
                cur_profit = new_profit;
            }
        }
    }
    return trip;
}

//--------------------------логика дрона------------------
void updateDrone(Drone& d, double dt, double now, vector<Order>& orders, vector<int>& queue) {
    if (d.state == DELIVERING) {
        double travel = V * dt;
        while (travel > 0 && d.state == DELIVERING) { //доставка
            if (travel >= d.leg_remain - 1e-12) {
                travel -= d.leg_remain;
                d.charge -= d.leg_remain;
                d.leg_remain = 0;
                if (d.current_leg < (int)d.trip.size()) {
                    int oid = d.trip[d.current_leg];
                    orders[oid].end_time = now;
                    orders[oid].delivered  = true;
                    orders[oid].profit = 20.0 - d.trip_distance / (double)d.trip.size();
                    d.current_leg++;
                    if (d.current_leg < (int)d.trip.size()) {
                        Point cur = orders[d.trip[d.current_leg - 1]].dest;
                        Point nxt = orders[d.trip[d.current_leg]].dest;
                        d.leg_remain = (double)cur.manhattan(nxt);
                    } else {
                        Point last = orders[d.trip.back()].dest;
                        d.leg_remain = (double)last.manhattan(depot);
                    }
                } else {
                    d.state = IDLE;
                    d.trip.clear();
                    d.trip_distance = 0;
                    d.current_leg = 0;
                    break;
                }
            } else {
                d.leg_remain -= travel;
                d.charge -= travel;
                travel = 0;
            }
        }
    }
    else if (d.state == CHARGING) { //подзарядка
        d.charge_time_remain -= dt;
        if (d.charge_time_remain <= 1e-9) {
            d.charge = d.max_charge;
            d.state = IDLE;
            d.charge_time_remain = 0;
        }
    }
    else if (d.state == IDLE) { //ожидание
        if (queue.empty()) return;

        vector<int> trip = greedySelect(orders, queue, N, d.charge);
        if (!trip.empty()) vnsImprove(orders, trip, d.charge);

        if (!trip.empty()) {
            double final_dist = tourDistance(orders, trip);
            if (final_dist > d.charge + 1e-9) trip.clear();
        }

        if (!trip.empty()) {
            double total_dist = tourDistance(orders, trip);
            set<int> taken(trip.begin(), trip.end());
            vector<int> new_queue;
            new_queue.reserve(queue.size());
            for (int oid : queue) {
                if (taken.count(oid)) orders[oid].start_time = now;
                else                  new_queue.push_back(oid);
            }
            queue.swap(new_queue);

            d.trip = trip;
            d.trip_distance = total_dist;
            d.state = DELIVERING;
            d.current_leg = 0;
            d.leg_remain = (double)depot.manhattan(orders[trip[0]].dest);
        } else {
            if (d.charge < d.max_charge - 1e-9) {
                d.state = CHARGING;
                d.charge_time_remain = R;
            } else {
                //убираем заказы, которые не доставить даже с полным зарядом
                vector<int> new_queue;
                for (int oid : queue)
                    if (2.0 * depot.manhattan(orders[oid].dest) <= B + 1e-9)
                        new_queue.push_back(oid);
                queue.swap(new_queue);
            }
        }
    }
}

//-----------------------------------main----------------------------
int main() {
    cout << "===симулятор Додо пиццы 2026===\n";
    int K;
    cout << "Введите количество дронов K: "; cin >> K;
    cout << "Введите скорость каждого дрона V: ";       cin >> V;
    cout << "Введите количество заказов, переносимых каждым дроном за один тур N: ";   cin >> N;
    cout << "Введите максимальный пробег без подзарядки каждого дрона B: ";     cin >> B;
    cout << "Введите время подзарядки каждого дрона R: ";    cin >> R;

    if (K < 1 || N < 1 || V <= 0 || B <= 0 || R < 0) {
        cerr << "Неверно введены параметры.\n" 
			<< "Должно соблюдаться следующее: K >=1, N>=1, V>0, B>0, R>0.\n";
        return 1;
    }

    cout << "\nЕсть возможность задавать координаты для точек заказов и выдачи случайно или самостоятельно.\n"
		<< "Введите r, если хотите задать координаты случайно. Введите m, если самостоятельно."; 
	char choice; 
	cin >> choice;

    set<pair<int,int>> used;
    vector<Point> high_pts(3), low_pts(10);

    if (choice == 'r' || choice == 'R') {
        unsigned seed = (unsigned)chrono::steady_clock::now().time_since_epoch().count();
        rng.seed(seed);
        auto gen = [&]() -> Point {
            while (true) {
                int x = uniform_int_distribution<int>(0, 9)(rng);
                int y = uniform_int_distribution<int>(0, 9)(rng);
                if (used.count({x, y})) continue;
                used.insert({x, y});
                return Point(x, y);
            }
        };
        depot = gen();
        for (auto& p : high_pts) p = gen();
        for (auto& p : low_pts)  p = gen();
        cout << "Seed: " << seed << "\n";
    } else {
        auto read_point = [&](const string& name) -> Point {
            while (true) {
                int x, y;
                cout << "Введите " << name << " координаты в пределах сетки 10х10: ";
                if (!(cin >> x >> y)) { cin.clear(); cin.ignore(10000,'\n'); continue; }
                if (x < 0 || x > 9 || y < 0 || y > 9) { cout << "Точки выходят за пределы сетки.\n"; continue; }
                if (used.count({x, y})) { cout << "Такие координаты уже используются.\n"; continue; }
                used.insert({x, y});
                return Point(x, y);
            }
        };
        depot = read_point("depot");
        for (int i = 0; i < 3;  i++) high_pts[i] = read_point("high-int point #" + to_string(i+1));
        for (int i = 0; i < 10; i++) low_pts[i]  = read_point("low-int point #"  + to_string(i+1));
    }

    cout << "\nТочка выдачи: (" << depot.x << "," << depot.y << ")\n";
    cout << "Точки заказов (интенсивность для Пуассона 5/ч): ";
    for (auto& p : high_pts) cout << "(" << p.x << "," << p.y << ") ";
    cout << "\nТочки заказов (интенсивность для Пуассона 0.1/ч):  ";
    for (auto& p : low_pts)  cout << "(" << p.x << "," << p.y << ") ";
    cout << "\n\n";

    //----------------------------------Симуляция---------------------------
    vector<Order> orders;
    vector<int> queue;
    vector<Drone> drones;
    drones.reserve(K);
    for (int i = 0; i < K; i++) drones.emplace_back(i, B);

    const double dt = 1.0 / 60.0;
    const double T  = 24.0;
    const int total_steps = (int)round(T / dt);
    int next_id = 0;

    for (int step = 0; step < total_steps; step++) {
        double t   = step * dt;
        double now = t + dt;

        if (t >= 8.0 && t < 20.0) {
            for (auto& p : high_pts) {
                poisson_distribution<int> pd(5.0 * dt);
                int n = pd(rng);
                for (int i = 0; i < n; i++) {
                    double gt = t + dt * uniform_real_distribution<double>(0, 1)(rng);
                    orders.emplace_back(next_id++, p, gt);
                    queue.push_back((int)orders.size() - 1);
                }
            }
        }
        for (auto& p : low_pts) {
            poisson_distribution<int> pd(0.1 * dt);
            int n = pd(rng);
            for (int i = 0; i < n; i++) {
                double gt = t + dt * uniform_real_distribution<double>(0, 1)(rng);
                orders.emplace_back(next_id++, p, gt);
                queue.push_back((int)orders.size() - 1);
            }
        }
        for (auto& d : drones) updateDrone(d, dt, now, orders, queue);
    }

    //--------------------------csv-таблица с историей заказов------------------------
    ofstream out("orders.csv");
    out << "order_id;delivery_x;delivery_y;generation_time_h;"
           "delivery_start_time_h;delivery_end_time_h;profit\n";
    out << fixed << setprecision(3);

    double total_profit = 0.0;
    int delivered = 0;
    for (auto& o : orders) {
        out << o.id << ";" << o.dest.x << ";" << o.dest.y << ";" << o.gen_time << ";";
        if (o.start_time >= 0) out << o.start_time; else out << "NA";
        out << ";";
        if (o.end_time   >= 0) out << o.end_time;   else out << "NA";
        out << ";" << o.profit << "\n";
        if (o.delivered) { total_profit += o.profit; delivered++; }
    }
    out.close();

    cout << "Симуляция завершена!\n";
    cout << "Всего заказов: " << orders.size() << "\n";
    cout << "Заказов доставлено: " << delivered << "\n";
    cout << "Заказов недоставлено: " << (orders.size() - delivered) << "\n";
    cout << "Общая прибыль: " << total_profit << "\n";
    cout << "Файл с историей заказов и их данными: orders.csv\n";
    return 0;
}
