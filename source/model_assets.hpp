#pragma once

#include <span>

#include "graphics_internal.hpp"

namespace application {

struct Vertex {
	float pos[3];
	float normal[3];
	float uv[2];
};

struct GpuBuffer {
	VkBuffer handle{};
	VmaAllocation allocation{};
};

struct ModelAssets {
	GpuBuffer vertices, indices;
	VkImage texture{};
	VmaAllocation texture_allocation{};
	VkImageView view{};
	VkSampler sampler{};

	bool upload(std::span<const Vertex> mesh, std::span<const uint32_t> elements, const char* png_path);
	void destroy();
};

} // namespace application
