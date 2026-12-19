#include "application.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include <imgui.h>

#include "mat4.hpp"

namespace application {

namespace {

using graphics::internal::context;

struct Vertex {
	float pos[3];
	float normal[3];
};

constexpr uint32_t N = 50; // вершин в каждом основании

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = nullptr;
VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_allocation = nullptr;
uint32_t index_count = 0;

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

// Порядок полей соответствует блоку std140 в shaders/scene.glsl.
struct alignas(16) SceneUniforms {
	m3d::Mat4 model{};
	m3d::Mat4 view_projection{};
	float eye[4]{};
	float light_direction[4]{ 0.0f, 0.0f, 0.0f, 1.0f }; // xyz — направление лучей, w — интенсивность
	float light_color[4]{ 1.0f, 1.0f, 1.0f, 1.0f };
	float ambient[4]{ 1.0f, 1.0f, 1.0f, 0.15f };       // rgb и интенсивность фонового света
	float albedo[4]{ 0.25f, 0.55f, 0.85f, 1.0f };
	float specular[4]{ 0.7f, 0.7f, 0.7f, 24.0f };      // rgb блика и показатель степени
};
static_assert(sizeof(SceneUniforms) == 224);
SceneUniforms scene;
VkBuffer uniform_buffer = VK_NULL_HANDLE;
VmaAllocation uniform_allocation = nullptr;
VkDescriptorSetLayout scene_layout = VK_NULL_HANDLE;
VkDescriptorPool scene_pool = VK_NULL_HANDLE;
VkDescriptorSet scene_set = VK_NULL_HANDLE;

int projection_type = 0;     // 0 - перспективная, 1 - ортографическая
float fov_deg = 60.0f;       // угол обзора (перспектива)
float ortho_height = 3.0f;   // половина высоты области видимости (ортографика)
float camera_position[3] = { 0.0f, 0.0f, 6.0f };
float camera_rotation[3] = {};
float light_azimuth = 60.0f;
float light_elevation = -15.0f;

// Преобразование цилиндра в мировые координаты.
const float default_position[3] = { 0.0f, 0.0f, 0.0f };
const float default_rotation[3] = { 20.0f, 30.0f, 0.0f };
const float default_scale[3] = { 1.0f, 1.0f, 1.0f };

float position[3] = { 0.0f, 0.0f, 0.0f };
float rotation_deg[3] = { 20.0f, 30.0f, 0.0f };
float scale_xyz[3] = { 1.0f, 1.0f, 1.0f };

// Цилиндр: ось вдоль Y, радиус 1, высота 2.
// Раздельные кольца дают радиальные нормали на стенке и осевые на крышках.
//   [0, N)      верхнее кольцо боковой стенки
//   [N, 2N)     нижнее кольцо боковой стенки
//   [2N, 3N)    верхнее кольцо крышки, 3N - центр верхней крышки
//   [3N+1, 4N+1) нижнее кольцо крышки, 4N+1 - центр нижней крышки
void buildCylinder(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices) {
	auto sideRing = [&](float y) {
		for (uint32_t i = 0; i < N; ++i) {
			const float a = 2.0f * m3d::pi * float(i) / float(N);
			const float x = std::cos(a), z = std::sin(a);
			vertices.push_back({ { x, y, z }, { x, 0.0f, z } });
		}
	};

	sideRing(1.0f);
	sideRing(-1.0f);
	for (float y : { 1.0f, -1.0f }) {
		for (uint32_t i = 0; i < N; ++i) {
			vertices.push_back({ { vertices[i].pos[0], y, vertices[i].pos[2] },
			                     { 0.0f, y, 0.0f } });
		}
		vertices.push_back({ { 0.0f, y, 0.0f }, { 0.0f, y, 0.0f } });
	}

	const uint32_t top_center = 3 * N;
	const uint32_t bottom_center = 4 * N + 1;

	for (uint32_t i = 0; i < N; ++i) {
		const uint32_t j = (i + 1) % N;

		// боковая грань
		indices.insert(indices.end(), { i, j, N + j, i, N + j, N + i });
		// верхняя крышка
		indices.insert(indices.end(), { top_center, 2 * N + j, 2 * N + i });
		// нижняя крышка
		indices.insert(indices.end(), { bottom_center, 3 * N + 1 + i, 3 * N + 1 + j });
	}
}

bool createBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                  VkBuffer& buffer, VmaAllocation& allocation) {
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
		         VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	VmaAllocationInfo info{};
	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                    &buffer, &allocation, &info) != VK_SUCCESS) {
		return false;
	}

	std::memcpy(info.pMappedData, data, size_t(size));
	return vmaFlushAllocation(context.allocator, allocation, 0, VK_WHOLE_SIZE) == VK_SUCCESS;
}

bool createSceneResources() {
	if (!createBuffer(&scene, sizeof(scene), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	                  uniform_buffer, uniform_allocation)) {
		return false;
	}

	const VkDescriptorSetLayoutBinding binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	const VkDescriptorSetLayoutCreateInfo layout = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1, .pBindings = &binding,
	};
	if (vkCreateDescriptorSetLayout(context.device, &layout, nullptr, &scene_layout) != VK_SUCCESS) {
		return false;
	}

	const VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1 };
	const VkDescriptorPoolCreateInfo pool = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &size,
	};
	if (vkCreateDescriptorPool(context.device, &pool, nullptr, &scene_pool) != VK_SUCCESS) {
		return false;
	}
	const VkDescriptorSetAllocateInfo alloc = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = scene_pool, .descriptorSetCount = 1, .pSetLayouts = &scene_layout,
	};
	if (vkAllocateDescriptorSets(context.device, &alloc, &scene_set) != VK_SUCCESS) {
		return false;
	}
	const VkDescriptorBufferInfo buffer = { uniform_buffer, 0, sizeof(scene) };
	const VkWriteDescriptorSet write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = scene_set, .dstBinding = 0, .descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &buffer,
	};
	vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
	return true;
}

VkShaderModule loadShader(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Failed to open shader '" << path
		          << "'. Run the app from the project root and compile shaders first\n";
		return VK_NULL_HANDLE;
	}

	const size_t size = size_t(file.tellg());
	std::vector<uint32_t> code(size / sizeof(uint32_t));
	file.seekg(0);
	file.read(reinterpret_cast<char*>(code.data()), std::streamsize(size));

	const VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = code.data(),
	};

	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(context.device, &info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module for '" << path << "'\n";
		return VK_NULL_HANDLE;
	}
	return module;
}

bool createPipeline() {
	VkShaderModule vert = loadShader("shaders/cylinder.vert.spv");
	VkShaderModule frag = loadShader("shaders/cylinder.frag.spv");
	if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE) {
		if (vert != VK_NULL_HANDLE) vkDestroyShaderModule(context.device, vert, nullptr);
		if (frag != VK_NULL_HANDLE) vkDestroyShaderModule(context.device, frag, nullptr);
		return false;
	}

	const VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vert,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = frag,
			.pName = "main",
		},
	};

	const VkVertexInputBindingDescription binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription attributes[] = {
		{ .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		  .offset = offsetof(Vertex, pos) },
		{ .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		  .offset = offsetof(Vertex, normal) },
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 2,
		.pVertexAttributeDescriptions = attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	// Viewport и scissor задаются при записи команд, чтобы работал ресайз окна
	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	// Отсечение граней выключено: из-за перевёрнутой оси Y порядок обхода меняется,
	// а скрытые грани всё равно убирает тест глубины.
	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	const VkPipelineColorBlendAttachmentState blend_attachment = {
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &blend_attachment,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};

	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &scene_layout,
	};

	bool ok = vkCreatePipelineLayout(context.device, &layout_info, nullptr,
	                                 &pipeline_layout) == VK_SUCCESS;

	if (ok) {
		const VkGraphicsPipelineCreateInfo pipeline_info = {
			.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
			.stageCount = 2,
			.pStages = stages,
			.pVertexInputState = &vertex_input,
			.pInputAssemblyState = &input_assembly,
			.pViewportState = &viewport_state,
			.pRasterizationState = &rasterization,
			.pMultisampleState = &multisample,
			.pDepthStencilState = &depth_stencil,
			.pColorBlendState = &color_blend,
			.pDynamicState = &dynamic,
			.layout = pipeline_layout,
			.renderPass = context.render_pass,
			.subpass = 0,
		};

		ok = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info,
		                               nullptr, &pipeline) == VK_SUCCESS;
	}

	vkDestroyShaderModule(context.device, vert, nullptr);
	vkDestroyShaderModule(context.device, frag, nullptr);

	if (!ok) {
		std::cerr << "Failed to create Vulkan graphics pipeline\n";
	}
	return ok;
}

void updateSceneUniforms() {
	using namespace m3d;

	const float aspect = float(context.swapchain_extent.width) /
	                     float(context.swapchain_extent.height);

	Mat4 model = scale(scale_xyz[0], scale_xyz[1], scale_xyz[2]);
	model = mul(rotateX(radians(rotation_deg[0])), model);
	model = mul(rotateY(radians(rotation_deg[1])), model);
	model = mul(rotateZ(radians(rotation_deg[2])), model);
	scene.model = mul(translate(position[0], position[1], position[2]), model);

	// View — обратная к преобразованию камеры T * Rz * Ry * Rx.
	const Mat4 rotation = mul(rotateX(radians(-camera_rotation[0])),
	                      mul(rotateY(radians(-camera_rotation[1])),
	                          rotateZ(radians(-camera_rotation[2]))));
	const Mat4 view = mul(rotation, translate(-camera_position[0], -camera_position[1], -camera_position[2]));

	const Mat4 proj = (projection_type == 0)
		? perspective(radians(fov_deg), aspect, 0.1f, 100.0f)
		: ortho(ortho_height, aspect, 0.1f, 100.0f);

	scene.view_projection = mul(proj, view);
	// В перспективе eye задаёт точку (w=1), в ортопроекции — направление к камере (w=0).
	for (int i = 0; i < 3; ++i) {
		scene.eye[i] = projection_type == 0 ? camera_position[i] : rotation.m[i * 4 + 2];
	}
	scene.eye[3] = projection_type == 0 ? 1.0f : 0.0f;

	const float azimuth = radians(light_azimuth), elevation = radians(light_elevation);
	scene.light_direction[0] = std::cos(elevation) * std::sin(azimuth);
	scene.light_direction[1] = std::sin(elevation);
	scene.light_direction[2] = -std::cos(elevation) * std::cos(azimuth);
}

} // namespace

bool initialize() {
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	buildCylinder(vertices, indices);
	index_count = uint32_t(indices.size());

	if (!createBuffer(vertices.data(), vertices.size() * sizeof(Vertex),
	                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertex_buffer, vertex_allocation)) {
		std::cerr << "Failed to create vertex buffer\n";
		return false;
	}

	if (!createBuffer(indices.data(), indices.size() * sizeof(uint32_t),
	                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT, index_buffer, index_allocation)) {
		std::cerr << "Failed to create index buffer\n";
		return false;
	}

	if (!createSceneResources()) {
		std::cerr << "Failed to create scene uniform buffer or descriptors\n";
		return false;
	}
	return createPipeline();
}

void shutdown() {
	vkQueueWaitIdle(context.graphics_queue);

	if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(context.device, pipeline, nullptr);
	if (pipeline_layout != VK_NULL_HANDLE)
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorPool(context.device, scene_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, scene_layout, nullptr);
	if (uniform_buffer != VK_NULL_HANDLE)
		vmaDestroyBuffer(context.allocator, uniform_buffer, uniform_allocation);
	if (index_buffer != VK_NULL_HANDLE)
		vmaDestroyBuffer(context.allocator, index_buffer, index_allocation);
	if (vertex_buffer != VK_NULL_HANDLE)
		vmaDestroyBuffer(context.allocator, vertex_buffer, vertex_allocation);
}

void update([[maybe_unused]] double time) {
	constexpr auto clamp = ImGuiSliderFlags_AlwaysClamp;
	ImGui::SetNextWindowPos(ImVec2(16, 16), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(360, 235), ImGuiCond_FirstUseEver);
	if (ImGui::Begin("Cylinder - Lab 2") && ImGui::BeginTabBar("Controls")) {
		if (ImGui::BeginTabItem("Camera")) {
			ImGui::SliderFloat3("Position", camera_position, -20.0f, 20.0f, "%.2f");
			ImGui::SliderFloat3("Rotation", camera_rotation, -180.0f, 180.0f, "%.0f deg");
			ImGui::RadioButton("Perspective", &projection_type, 0);
			ImGui::SameLine();
			ImGui::RadioButton("Orthographic", &projection_type, 1);
			if (projection_type == 0) {
				ImGui::SliderFloat("FOV", &fov_deg, 20.0f, 120.0f, "%.0f deg", clamp);
			} else {
				ImGui::SliderFloat("Ortho half-height", &ortho_height, 1.0f, 10.0f, "%.2f", clamp);
			}
			if (ImGui::Button("Reset camera")) {
				camera_position[0] = camera_position[1] = 0.0f;
				camera_position[2] = 6.0f;
				camera_rotation[0] = camera_rotation[1] = camera_rotation[2] = 0.0f;
				projection_type = 0;
				fov_deg = 60.0f;
				ortho_height = 3.0f;
			}
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Light")) {
			ImGui::SeparatorText("Directional light");
			ImGui::SliderFloat("Ray azimuth", &light_azimuth, -180.0f, 180.0f, "%.0f deg");
			ImGui::SliderFloat("Ray elevation", &light_elevation, -90.0f, 90.0f, "%.0f deg", clamp);
			ImGui::ColorEdit3("Light color", scene.light_color);
			ImGui::SliderFloat("Intensity", &scene.light_direction[3], 0.0f, 4.0f, "%.2f", clamp);
			ImGui::SeparatorText("Ambient light");
			ImGui::ColorEdit3("Ambient color", scene.ambient);
			ImGui::SliderFloat("Ambient intensity", &scene.ambient[3], 0.0f, 1.0f, "%.2f", clamp);
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Material")) {
			ImGui::ColorEdit3("Albedo", scene.albedo);
			ImGui::ColorEdit3("Specular color", scene.specular);
			ImGui::SliderFloat("Shininess", &scene.specular[3], 1.0f, 128.0f, "%.0f", clamp);
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Transform")) {
			ImGui::SliderFloat3("Object position", position, -3.0f, 3.0f);
			ImGui::SliderFloat3("Object rotation", rotation_deg, -180.0f, 180.0f, "%.0f deg");
			ImGui::SliderFloat3("Scale", scale_xyz, 0.1f, 3.0f, "%.2f", clamp);
			if (ImGui::Button("Reset transform")) {
				for (int i = 0; i < 3; ++i) {
					position[i] = default_position[i];
					rotation_deg[i] = default_rotation[i];
					scale_xyz[i] = default_scale[i];
				}
			}
			ImGui::EndTabItem();
		}
		ImGui::EndTabBar();
	}
	ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
	VkCommandBuffer cb = fd.command_buffer;
	if (cb == VK_NULL_HANDLE) {
		return;
	}

	vkResetCommandBuffer(cb, 0);

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(cb, &begin);

	// Render pass имеет два вложения: цвет (0) и глубина (1), оба очищаются
	VkClearValue clear_values[2]{};
	clear_values[0].color = { { 0.08f, 0.08f, 0.10f, 1.0f } };
	clear_values[1].depthStencil = { 1.0f, 0 };

	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(cb, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

	vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = float(context.swapchain_extent.width),
		.height = float(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	vkCmdSetViewport(cb, 0, 1, &viewport);

	const VkRect2D scissor = { .offset = { 0, 0 }, .extent = context.swapchain_extent };
	vkCmdSetScissor(cb, 0, 1, &scissor);

	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(cb, 0, 1, &vertex_buffer, &offset);
	vkCmdBindIndexBuffer(cb, index_buffer, 0, VK_INDEX_TYPE_UINT32);

	// prepare() уже дождался fence предыдущего кадра: uniform-буфер можно обновлять.
	updateSceneUniforms();
	if (vmaCopyMemoryToAllocation(context.allocator, &scene, uniform_allocation, 0, sizeof(scene)) == VK_SUCCESS) {
		vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        0, 1, &scene_set, 0, nullptr);
		vkCmdDrawIndexed(cb, index_count, 1, 0, 0, 0);
	} else {
		std::cerr << "Failed to update scene uniform buffer\n";
	}

	vkCmdEndRenderPass(cb);
	vkEndCommandBuffer(cb);
}

} // namespace application
