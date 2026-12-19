#pragma once

#include <cmath>

// Матрицы 4x4, хранение ПО СТОЛБЦАМ (как в GLSL): m[столбец * 4 + строка].
// Конвенции Vulkan: ось Y направлена вниз, глубина в диапазоне [0, 1].
// Камера смотрит вдоль -Z.
namespace m3d {

constexpr float pi = 3.14159265358979f;

inline float radians(float degrees) { return degrees * pi / 180.0f; }

struct Mat4 {
	float m[16];
};

inline Mat4 identity() {
	Mat4 r{};
	r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
	return r;
}

// r = a * b (сначала применяется b, потом a)
inline Mat4 mul(const Mat4& a, const Mat4& b) {
	Mat4 r{};
	for (int c = 0; c < 4; ++c) {
		for (int row = 0; row < 4; ++row) {
			for (int k = 0; k < 4; ++k) {
				r.m[c * 4 + row] += a.m[k * 4 + row] * b.m[c * 4 + k];
			}
		}
	}
	return r;
}

inline Mat4 translate(float x, float y, float z) {
	Mat4 r = identity();
	r.m[12] = x;
	r.m[13] = y;
	r.m[14] = z;
	return r;
}

inline Mat4 scale(float x, float y, float z) {
	Mat4 r = identity();
	r.m[0] = x;
	r.m[5] = y;
	r.m[10] = z;
	return r;
}

inline Mat4 rotateX(float a) {
	Mat4 r = identity();
	r.m[5] = std::cos(a);
	r.m[9] = -std::sin(a);
	r.m[6] = std::sin(a);
	r.m[10] = std::cos(a);
	return r;
}

inline Mat4 rotateY(float a) {
	Mat4 r = identity();
	r.m[0] = std::cos(a);
	r.m[8] = std::sin(a);
	r.m[2] = -std::sin(a);
	r.m[10] = std::cos(a);
	return r;
}

inline Mat4 rotateZ(float a) {
	Mat4 r = identity();
	r.m[0] = std::cos(a);
	r.m[4] = -std::sin(a);
	r.m[1] = std::sin(a);
	r.m[5] = std::cos(a);
	return r;
}

// Перспективная проекция. fovY в радианах.
// Y перевёрнут (-t), чтобы картинка не была зеркальной по вертикали в Vulkan.
inline Mat4 perspective(float fovY, float aspect, float n, float f) {
	const float t = 1.0f / std::tan(fovY * 0.5f);
	Mat4 r{};
	r.m[0] = t / aspect;
	r.m[5] = -t;
	r.m[10] = f / (n - f);
	r.m[11] = -1.0f;
	r.m[14] = n * f / (n - f);
	return r;
}

// Ортографическая проекция. halfHeight - половина высоты видимой области.
inline Mat4 ortho(float halfHeight, float aspect, float n, float f) {
	Mat4 r{};
	r.m[0] = 1.0f / (halfHeight * aspect);
	r.m[5] = -1.0f / halfHeight;
	r.m[10] = 1.0f / (n - f);
	r.m[14] = n / (n - f);
	r.m[15] = 1.0f;
	return r;
}

} // namespace m3d