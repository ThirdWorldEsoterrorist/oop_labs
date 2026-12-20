//g++ -std=c++17 -Wall -Wextra -O2 matrix_test.cpp -o matrix_test

#include "matrix.h"
#include <iostream>
#include <string>
#include <type_traits>

static int gPassed = 0;
static int gFailed = 0;

//да ну по сто раз писать проверки, с Лоткой-Вольтеррой хватило
#define CHECK(cond, msg) do {                                            \
    if (cond) { ++gPassed; std::cout << "[PASS] " << msg << "\n"; }      \
    else      { ++gFailed; std::cout << "[FAIL] " << msg << "\n"; }      \
} while (0)

#define CHECK_THROW(expr, ExType, msg) do {                              \
    bool caught = false;                                                 \
    try { (void)(expr); }                                                \
    catch (const ExType& e) {                                            \
        caught = true;                                                   \
        std::cout << "исключение: " << e.what() << "\n";                 \
    }                                                                    \
    catch (const std::exception& e) {                                    \
        std::cout << "неожиданный тип: " << e.what() << "\n";            \
    }                                                                    \
    if (caught) { ++gPassed; std::cout << "[PASS] " << msg << "\n"; }    \
    else        { ++gFailed; std::cout << "[FAIL] " << msg << "\n"; }    \
} while (0)

//-------------------main---------------------

int main() {
    std::cout << "Тестирование Matrix<T>\n";

    // 1. float
    std::cout << "\n1. Инициализация float-матрицы\n";
    Matrix<float> mf(2, 3);
    mf.at(0,0) = 1.5f;  mf.at(0,1) = 2.5f;  mf.at(0,2) = 3.5f;
    mf.at(1,0) = 4.5f;  mf.at(1,1) = 5.5f;  mf.at(1,2) = 6.5f;
    std::cout << "Matrix<float> mf (2x3):\n" << mf << "\n";
    CHECK(mf.getRows() == 2 && mf.getCols() == 3, "float-матрица 2x3 создана");
    CHECK(mf.at(0,0) == 1.5f && mf.at(1,2) == 6.5f, "элементы float-матрицы корректны");

    // 2. in
    std::cout << "\n2. Инициализация int-матрицы\n";
    Matrix<int> mi(2, 3);
    mi.at(0,0) = 1;  mi.at(0,1) = 2;  mi.at(0,2) = 3;
    mi.at(1,0) = 4;  mi.at(1,1) = 5;  mi.at(1,2) = 6;
    std::cout << "Matrix<int> mi (2x3):\n" << mi << "\n";
    CHECK(mi.getRows() == 2 && mi.getCols() == 3, "int-матрица 2x3 создана");
    CHECK(mi.at(1,2) == 6, "элементы int-матрицы корректны");

    // 3. Копирующее присваивание
    std::cout << "\n3. Присваивание int-матрице от int-матрицы\n";
    Matrix<int> mi2(2, 3);
    mi2 = mi;
    std::cout << "mi2 после присваивания:\n" << mi2 << "\n";
    CHECK(mi2.getRows() == 2 && mi2.getCols() == 3, "размеры скопированы");
    CHECK(mi2.at(0,0) == 1 && mi2.at(1,2) == 6, "значения скопированы");

    // 4. Запрет смешивания типов
	// Ну тут, правда, только так, ибо с ошибкой скомпилировать такое низя
    std::cout << "\n4. Присваивание int-матрице от float-матрицы (ошибка типов)\n";
    static_assert(!std::is_convertible_v<Matrix<float>, Matrix<int>>, "...");
    static_assert(!std::is_assignable_v<Matrix<int>&, const Matrix<float>&>, "...");
    static_assert(!std::is_convertible_v<Matrix<int>, Matrix<float>>, "...");
    static_assert(!std::is_assignable_v<Matrix<float>&, const Matrix<int>&>, "...");
    std::cout << "[PASS] Компилятор запрещает взаимодействие int и float матриц\n";
    ++gPassed;

    // 5. + / -
    std::cout << "\n5. operator+ и operator- на int-матрицах\n";
    Matrix<int> a(2, 2), b(2, 2);
    a.at(0,0) = 1;  a.at(0,1) = 2;  a.at(1,0) = 3;  a.at(1,1) = 4;
    b.at(0,0) = 5;  b.at(0,1) = 6;  b.at(1,0) = 7;  b.at(1,1) = 8;
    Matrix<int> sum  = a + b;
    Matrix<int> diff = a - b;
    std::cout << "a + b:\n" << sum  << "\n";
    std::cout << "a - b:\n" << diff << "\n";
    CHECK(sum.at(0,0) == 6  && sum.at(1,1) == 12,  "a + b корректно");
    CHECK(diff.at(0,0) == -4 && diff.at(1,1) == -4, "a - b корректно");

    // 6. + разных размеров
    std::cout << "\n6. operator+ разных размеров (ошибка) \n";
    Matrix<int> c(2, 3), d(3, 2);
    CHECK_THROW(c + d, std::invalid_argument, "c + d невозможно");

    // 7. скаляр
    std::cout << "\n7. operator* float-матрицы на скаляр\n";
    Matrix<float> scaled = mf * 2.5f;
    std::cout << "mf * 2.5f:\n" << scaled << "\n";
    CHECK(scaled.getRows() == 2 && scaled.getCols() == 3, "размеры сохранены");
    CHECK(scaled.at(0,0) == 1.5f * 2.5f && scaled.at(1,2) == 6.5f * 2.5f,
          "скалярное умножение корректно");

    // 8. матричное умножение
    std::cout << "\n8. operator* двух float-матриц\n";
    Matrix<float> f1(2, 3), f2(3, 2);
    f1.at(0,0)=1; f1.at(0,1)=2; f1.at(0,2)=3;
    f1.at(1,0)=4; f1.at(1,1)=5; f1.at(1,2)=6;
    f2.at(0,0)=1; f2.at(0,1)=2;
    f2.at(1,0)=3; f2.at(1,1)=4;
    f2.at(2,0)=5; f2.at(2,1)=6;
    Matrix<float> prod = f1 * f2;
    std::cout << "f1 * f2:\n" << prod << "\n";
    CHECK(prod.getRows() == 2 && prod.getCols() == 2, "результат 2x2");
    CHECK(prod.at(0,0) == 22.0f && prod.at(0,1) == 28.0f &&
          prod.at(1,0) == 49.0f && prod.at(1,1) == 64.0f,
          "значения матричного произведения корректны");

    // 9. несовместимые размеры
    std::cout << "\n9. operator* несовместимых размеров (ошибка)\n";
    Matrix<float> f3(2, 3), f4(2, 3);
    CHECK_THROW(f3 * f4, std::invalid_argument, "f3 * f4 невозможно");

    // 10. Конструктор копии для float-матрицы
    std::cout << "\n10. Конструктор копии для float-матрицы\n";
    // Создаём новую float-матрицу через конструктор копии
    Matrix<float> mf_copy(mf);
    std::cout << "mf (оригинал):\n" << mf << "\n";
    std::cout << "mf_copy (создана конструктором копии):\n" << mf_copy << "\n";

    CHECK(mf_copy.getRows() == mf.getRows() &&
          mf_copy.getCols() == mf.getCols(),
          "конструктор копии: размеры совпадают с оригиналом");

    CHECK(mf_copy.at(0,0) == mf.at(0,0) &&
          mf_copy.at(0,1) == mf.at(0,1) &&
          mf_copy.at(0,2) == mf.at(0,2) &&
          mf_copy.at(1,0) == mf.at(1,0) &&
          mf_copy.at(1,1) == mf.at(1,1) &&
          mf_copy.at(1,2) == mf.at(1,2),
          "конструктор копии: все элементы скопированы");

    // Проверка глубокого копирования: изменение копии не должно затрагивать оригинал
    mf_copy.at(0,0) = 999.0f;
    mf_copy.at(1,2) = -1.0f;
    CHECK(mf.at(0,0) == 1.5f && mf.at(1,2) == 6.5f,
          "глубокое копирование: изменение копии не влияет на оригинал");

    // Проверка, что копия действительно независима
    CHECK(mf_copy.at(0,0) == 999.0f && mf_copy.at(1,2) == -1.0f,
          "копия содержит изменённые значения");

    std::cout << "\n=== Итог: PASSED=" << gPassed
              << ", FAILED=" << gFailed << " ===\n";
    return gFailed == 0 ? 0 : 1;
}