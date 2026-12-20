#ifndef MATRIX_H
#define MATRIX_H

#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <algorithm>
#include <type_traits>
#include <cstring>

template <typename T>
class Matrix {
    static_assert(std::is_arithmetic_v<T>,
                  "Matrix<T>: T должен быть арифметическим типом");

private:
    int rows, cols;
    T* data;
    inline size_t idx(int i, int j) const noexcept {
        return static_cast<size_t>(i) * cols + static_cast<size_t>(j);
    }

public:
    Matrix() noexcept : rows(0), cols(0), data(nullptr) {}

    Matrix(int r, int c, T init = T{}) : rows(r), cols(c), data(nullptr) {
        if (r <= 0 || c <= 0)
            throw std::invalid_argument("Недопустимые размеры матрицы");
        data = new T[static_cast<size_t>(r) * c];
        std::fill(data, data + static_cast<size_t>(r) * c, init);
    }

    // Конструктор копии
    // Создаёт новую матрицу с теми же размерами и значениями.
    // Для «пустой» матрицы (rows==0 или cols==0) выделение памяти не нужно.
    Matrix(const Matrix& other)
        : rows(other.rows), cols(other.cols), data(nullptr) {
        const size_t n = static_cast<size_t>(rows) * cols;
        if (n > 0) {
            data = new T[n];
            std::copy(other.data, other.data + n, data);
        }
    }

    Matrix(Matrix&& other) noexcept
        : rows(other.rows), cols(other.cols), data(other.data) {
        other.rows = 0;
        other.cols = 0;
        other.data = nullptr;
    }

    ~Matrix() { delete[] data; }

    Matrix& operator=(const Matrix& other) {
        if (this == &other) return *this;
        size_t n = static_cast<size_t>(other.rows) * other.cols;
        T* newData = (n > 0) ? new T[n] : nullptr;
        if (n > 0) std::copy(other.data, other.data + n, newData);
        delete[] data;
        rows = other.rows;
        cols = other.cols;
        data = newData;
        return *this;
    }

    Matrix& operator=(Matrix&& other) noexcept {
        if (this == &other) return *this;
        delete[] data;
        rows = other.rows;
        cols = other.cols;
        data = other.data;
        other.rows = other.cols = 0;
        other.data = nullptr;
        return *this;
    }

    // Доступ
    int getRows() const noexcept { return rows; }
    int getCols() const noexcept { return cols; }

    T& at(int i, int j) {
        if (i < 0 || i >= rows || j < 0 || j >= cols)
            throw std::out_of_range("Индекс вне диапазона");
        return data[idx(i, j)];
    }
    const T& at(int i, int j) const {
        if (i < 0 || i >= rows || j < 0 || j >= cols)
            throw std::out_of_range("Индекс вне диапазона");
        return data[idx(i, j)];
    }

    // Бинарные операции
    Matrix operator+(const Matrix& other) const {
        if (rows != other.rows || cols != other.cols)
            throw std::invalid_argument("Сложение: размеры не совпадают");
        Matrix result(rows, cols);
        size_t n = static_cast<size_t>(rows) * cols;
        for (size_t k = 0; k < n; ++k)
            result.data[k] = data[k] + other.data[k];
        return result;
    }

    Matrix operator-(const Matrix& other) const {
        if (rows != other.rows || cols != other.cols)
            throw std::invalid_argument("Вычитание: размеры не совпадают");
        Matrix result(rows, cols);
        size_t n = static_cast<size_t>(rows) * cols;
        for (size_t k = 0; k < n; ++k)
            result.data[k] = data[k] - other.data[k];
        return result;
    }

    Matrix operator*(T scalar) const {
        Matrix result(rows, cols);
        size_t n = static_cast<size_t>(rows) * cols;
        for (size_t k = 0; k < n; ++k)
            result.data[k] = data[k] * scalar;
        return result;
    }

    Matrix operator*(const Matrix& other) const {
        if (cols != other.rows)
            throw std::invalid_argument("Умножение: cols(A) != rows(B)");

        Matrix result(rows, other.cols, T{});
        const int Acols = cols;
        const int Bcols = other.cols;

        for (int i = 0; i < rows; ++i) {
            T* rowRes     = result.data + static_cast<size_t>(i) * Bcols;
            const T* rowA = data        + static_cast<size_t>(i) * Acols;
            for (int k = 0; k < Acols; ++k) {
                const T aik   = rowA[k];
                const T* rowB = other.data + static_cast<size_t>(k) * Bcols;
                for (int j = 0; j < Bcols; ++j)
                    rowRes[j] += aik * rowB[j];
            }
        }
        return result;
    }

    // Унарные операторы
    Matrix& operator+=(const Matrix& other) {
        if (rows != other.rows || cols != other.cols)
            throw std::invalid_argument("+=: размеры не совпадают");
        size_t n = static_cast<size_t>(rows) * cols;
        for (size_t k = 0; k < n; ++k) data[k] += other.data[k];
        return *this;
    }

    Matrix& operator-=(const Matrix& other) {
        if (rows != other.rows || cols != other.cols)
            throw std::invalid_argument("-=: размеры не совпадают");
        size_t n = static_cast<size_t>(rows) * cols;
        for (size_t k = 0; k < n; ++k) data[k] -= other.data[k];
        return *this;
    }

    // Вывод
    friend std::ostream& operator<<(std::ostream& os, const Matrix& m) {
        if (m.rows == 0) { os << "[пустая матрица]"; return os; }

        if constexpr (std::is_floating_point_v<T>) {
            os << std::fixed << std::setprecision(6);
        }

        for (int i = 0; i < m.rows; ++i) {
            for (int j = 0; j < m.cols; ++j) {
                os << std::setw(14) << m.data[m.idx(i, j)];
                if (j < m.cols - 1) os << " ";
            }
            if (i < m.rows - 1) os << "\n";
        }
        return os;
    }
};

// умножение на скаляр, от расстановки множителей
template <typename T> Matrix<T> operator*(T scalar, const Matrix<T>& m) { return m * scalar; } 

#endif // MATRIX_H
