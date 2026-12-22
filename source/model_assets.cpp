#include "model_assets.hpp"

#include <iostream>
#include <vector>

#include <png.h>

namespace application {

namespace {
using graphics::internal::context;

constexpr VkFormat albedo_format = VK_FORMAT_R8G8B8A8_SRGB;
constexpr VkImageSubresourceRange color_range = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

bool readPng(const char* path, std::vector<unsigned char>& pixels, VkExtent3D& extent) {
	png_image image{};
	image.version = PNG_IMAGE_VERSION;
	if (!png_image_begin_read_from_file(&image, path)) {
		std::cerr << path << ": " << image.message << '\n';
		png_image_free(&image);
		return false;
	}

	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	const auto limit = properties.limits.maxImageDimension2D;
	if (image.width > limit || image.height > limit) {
		std::cerr << path << " exceeds the device texture size limit\n";
		png_image_free(&image);
		return false;
	}

	image.format = PNG_FORMAT_RGBA;
	extent = { image.width, image.height, 1 };
	pixels.resize(PNG_IMAGE_SIZE(image));
	const bool ok = png_image_finish_read(&image, nullptr, pixels.data(), 0, nullptr) != 0;
	if (!ok) std::cerr << path << ": " << image.message << '\n';
	png_image_free(&image);
	return ok;
}

bool allocateBuffer(GpuBuffer& buffer, VkDeviceSize bytes, VkBufferUsageFlags usage,
                    const VmaAllocationCreateInfo& memory) {
	const VkBufferCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = bytes, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	return vmaCreateBuffer(context.allocator, &info, &memory,
	                       &buffer.handle, &buffer.allocation, nullptr) == VK_SUCCESS;
}
} // namespace

bool ModelAssets::upload(std::span<const Vertex> mesh, std::span<const uint32_t> elements,
                         const char* png_path) {
	std::vector<unsigned char> pixels;
	VkExtent3D extent{};
	if (!readPng(png_path, pixels, extent)) return false;

	const VmaAllocationCreateInfo gpu_memory = {
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
		.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
	};
	const VkDeviceSize mesh_bytes = mesh.size_bytes();
	const VkDeviceSize index_bytes = elements.size_bytes();
	if (!allocateBuffer(vertices, mesh_bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
	                    VK_BUFFER_USAGE_TRANSFER_DST_BIT, gpu_memory) ||
	    !allocateBuffer(indices, index_bytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
	                    VK_BUFFER_USAGE_TRANSFER_DST_BIT, gpu_memory)) return false;

	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D, .format = albedo_format, .extent = extent,
		.mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	if (vmaCreateImage(context.allocator, &image_info, &gpu_memory, &texture,
	                   &texture_allocation, nullptr) != VK_SUCCESS) return false;

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = texture, .viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = albedo_format, .subresourceRange = color_range,
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &view) != VK_SUCCESS) return false;

	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	};
	if (vkCreateSampler(context.device, &sampler_info, nullptr, &sampler) != VK_SUCCESS) return false;

	// В staging-буфере подряд лежат вершины, индексы uint32 и пиксели RGBA8.
	const VkDeviceSize pixel_offset = mesh_bytes + index_bytes;
	const VmaAllocationCreateInfo host_memory = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};
	GpuBuffer staging;
	if (!allocateBuffer(staging, pixel_offset + pixels.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                    host_memory)) return false;

	auto stage = [&](VkDeviceSize offset, const void* data, VkDeviceSize size) {
		return vmaCopyMemoryToAllocation(context.allocator, data, staging.allocation,
		                                 offset, size) == VK_SUCCESS;
	};
	const bool staged = stage(0, mesh.data(), mesh_bytes) &&
	                    stage(mesh_bytes, elements.data(), index_bytes) &&
	                    stage(pixel_offset, pixels.data(), pixels.size());

	const bool uploaded = staged && graphics::internal::submitImmediate([&](VkCommandBuffer cb) {
		const VkBufferCopy vertex_copy = { 0, 0, mesh_bytes };
		const VkBufferCopy index_copy = { mesh_bytes, 0, index_bytes };
		vkCmdCopyBuffer(cb, staging.handle, vertices.handle, 1, &vertex_copy);
		vkCmdCopyBuffer(cb, staging.handle, indices.handle, 1, &index_copy);

		VkImageMemoryBarrier image_barrier = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = texture, .subresourceRange = color_range,
		};
		vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		                     0, 0, nullptr, 0, nullptr, 1, &image_barrier);
		const VkBufferImageCopy image_copy = {
			.bufferOffset = pixel_offset,
			.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, .imageExtent = extent,
		};
		vkCmdCopyBufferToImage(cb, staging.handle, texture, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		                       1, &image_copy);

		const VkMemoryBarrier geometry_barrier = {
			.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT,
		};
		image_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		image_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		image_barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		image_barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
		                     VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
		                     0, 1, &geometry_barrier, 0, nullptr, 1, &image_barrier);
	});
	vmaDestroyBuffer(context.allocator, staging.handle, staging.allocation);
	return uploaded;
}

void ModelAssets::destroy() {
	vkDestroySampler(context.device, sampler, nullptr);
	vkDestroyImageView(context.device, view, nullptr);
	vmaDestroyImage(context.allocator, texture, texture_allocation);
	vmaDestroyBuffer(context.allocator, indices.handle, indices.allocation);
	vmaDestroyBuffer(context.allocator, vertices.handle, vertices.allocation);
}

} // namespace application
