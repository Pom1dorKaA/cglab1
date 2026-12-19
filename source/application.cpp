#include "application.hpp"

#include <cmath>
#include <cstddef>
#include <array>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include <imgui.h>

// Path to the directory with compiled shaders, provided by CMakeLists.txt.
#ifndef SHADER_DIR
#define SHADER_DIR "shaders"
#endif

namespace application {

namespace {

using graphics::internal::context;

// ---------------------------------------------------------------------------
// Minimal column-major 4x4 matrix math (matches the layout of GLSL mat4).
// ---------------------------------------------------------------------------

struct Mat4 {
	float m[16] = {};
};

Mat4 identity() {
	Mat4 result;
	result.m[0] = result.m[5] = result.m[10] = result.m[15] = 1.0f;
	return result;
}

// Returns a * b (columns of b are transformed by a, like in GLSL).
Mat4 multiply(const Mat4& a, const Mat4& b) {
	Mat4 result;
	for (uint32_t column = 0; column < 4; ++column) {
		for (uint32_t row = 0; row < 4; ++row) {
			float sum = 0.0f;
			for (uint32_t k = 0; k < 4; ++k) {
				sum += a.m[k * 4 + row] * b.m[column * 4 + k];
			}
			result.m[column * 4 + row] = sum;
		}
	}
	return result;
}

Mat4 translation(float x, float y, float z) {
	Mat4 result = identity();
	result.m[12] = x;
	result.m[13] = y;
	result.m[14] = z;
	return result;
}

Mat4 rotationX(float radians) {
	const float c = std::cos(radians);
	const float s = std::sin(radians);
	Mat4 result = identity();
	result.m[5] = c;
	result.m[6] = s;
	result.m[9] = -s;
	result.m[10] = c;
	return result;
}

Mat4 rotationY(float radians) {
	const float c = std::cos(radians);
	const float s = std::sin(radians);
	Mat4 result = identity();
	result.m[0] = c;
	result.m[2] = -s;
	result.m[8] = s;
	result.m[10] = c;
	return result;
}

Mat4 rotationZ(float radians) {
	const float c = std::cos(radians);
	const float s = std::sin(radians);
	Mat4 result = identity();
	result.m[0] = c;
	result.m[1] = s;
	result.m[4] = -s;
	result.m[5] = c;
	return result;
}

// Right-handed perspective projection, looking down the -Z axis.
Mat4 perspective(float fieldOfViewRadians, float aspect, float nearPlane, float farPlane) {
	const float f = 1.0f / std::tan(fieldOfViewRadians * 0.5f);

	Mat4 result;
	result.m[0] = f / aspect;
	result.m[5] = f;
	result.m[10] = (farPlane + nearPlane) / (nearPlane - farPlane);
	result.m[11] = -1.0f;
	result.m[14] = (2.0f * farPlane * nearPlane) / (nearPlane - farPlane);
	return result;
}

// Right-handed orthographic projection.
Mat4 orthographic(float left, float right, float bottom, float top, float nearPlane,
				  float farPlane) {
	Mat4 result;
	result.m[0] = 2.0f / (right - left);
	result.m[5] = 2.0f / (top - bottom);
	result.m[10] = -2.0f / (farPlane - nearPlane);
	result.m[12] = -(right + left) / (right - left);
	result.m[13] = -(top + bottom) / (top - bottom);
	result.m[14] = -(farPlane + nearPlane) / (farPlane - nearPlane);
	result.m[15] = 1.0f;
	return result;
}

constexpr float degreesToRadians(float degrees) {
	return degrees * 3.14159265358979323846f / 180.0f;
}

// ---------------------------------------------------------------------------
// Cone geometry generation.
// ---------------------------------------------------------------------------

struct Vertex {
	std::array<float, 3> position;
	std::array<float, 3> normal;
	std::array<float, 3> color;
};

void buildCone(std::vector<Vertex>& vertices, std::vector<uint16_t>& indices) {
	constexpr uint32_t segments = 48;
	constexpr float radius = 1.0f;
	constexpr float halfHeight = 1.0f;

	// Side normals: for a cone with apex at (0, halfHeight) and base radius
	// `radius`, the outward normal at angle theta is normalize(H*cos, r, H*sin)
	// where H is the full height.
	auto sideNormal = [radius, halfHeight](float theta) {
		const float fullHeight = 2.0f * halfHeight;
		std::array<float, 3> n = {fullHeight * std::cos(theta), radius,
								  fullHeight * std::sin(theta)};
		const float length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
		n[0] /= length;
		n[1] /= length;
		n[2] /= length;
		return n;
	};

	// Vertical gradient from the apex to the base: bright at the top,
	// saturated at the bottom.
	const std::array<float, 3> apexColor = {1.00f, 0.90f, 0.45f};
	const std::array<float, 3> baseSideColor = {0.70f, 0.15f, 0.05f};
	const std::array<float, 3> baseColor = {0.35f, 0.10f, 0.05f};

	auto gradientColor = [apexColor, baseSideColor, halfHeight](float y) {
		// t = 0 at the apex, t = 1 at the base.
		const float t = (halfHeight - y) / (2.0f * halfHeight);
		std::array<float, 3> color;
		for (uint32_t i = 0; i < 3; ++i) {
			color[i] = apexColor[i] + (baseSideColor[i] - apexColor[i]) * t;
		}
		return color;
	};

	// Vertex 0: apex (smooth side normal, averaged over neighboring faces).
	{
		Vertex apex;
		apex.position = {0.0f, halfHeight, 0.0f};
		// Average of normals of the first and last side segments.
		const std::array<float, 3> n0 = sideNormal(0.0f);
		const std::array<float, 3> n1 =
			sideNormal(2.0f * 3.14159265f * float(segments - 1) / float(segments));
		apex.normal = {
			(n0[0] + n1[0]) * 0.5f,
			(n0[1] + n1[1]) * 0.5f,
			(n0[2] + n1[2]) * 0.5f,
		};
		const float length = std::sqrt(apex.normal[0] * apex.normal[0] +
									   apex.normal[1] * apex.normal[1] +
									   apex.normal[2] * apex.normal[2]);
		apex.normal[0] /= length;
		apex.normal[1] /= length;
		apex.normal[2] /= length;
		apex.color = gradientColor(halfHeight);
		vertices.push_back(apex);
	}

	// Vertices 1..segments: side base ring (smooth shading, no seam needed).
	for (uint32_t i = 0; i < segments; ++i) {
		const float theta = 2.0f * 3.14159265358979323846f * float(i) / float(segments);
		Vertex vertex;
		vertex.position = {radius * std::cos(theta), -halfHeight, radius * std::sin(theta)};
		vertex.normal = sideNormal(theta);
		vertex.color = gradientColor(-halfHeight);
		vertices.push_back(vertex);
	}

	// Vertex segments+1: base center.
	{
		Vertex center;
		center.position = {0.0f, -halfHeight, 0.0f};
		center.normal = {0.0f, -1.0f, 0.0f};
		center.color = baseColor;
		vertices.push_back(center);
	}

	// Vertices segments+2..2*segments+1: separate base ring (flat bottom
	// normal, so the normals differ from the side ring).
	for (uint32_t i = 0; i < segments; ++i) {
		const float theta = 2.0f * 3.14159265358979323846f * float(i) / float(segments);
		Vertex vertex;
		vertex.position = {radius * std::cos(theta), -halfHeight, radius * std::sin(theta)};
		vertex.normal = {0.0f, -1.0f, 0.0f};
		vertex.color = baseColor;
		vertices.push_back(vertex);
	}

	// Side triangles: counter-clockwise when seen from outside.
	for (uint32_t i = 0; i < segments; ++i) {
		const uint16_t current = uint16_t(1 + i);
		const uint16_t next = uint16_t(1 + (i + 1) % segments);
		indices.push_back(0);
		indices.push_back(next);
		indices.push_back(current);
	}

	// Base fan: counter-clockwise when seen from below (outside).
	const uint16_t centerIndex = uint16_t(segments + 1);
	for (uint32_t i = 0; i < segments; ++i) {
		const uint16_t current = uint16_t(segments + 2 + i);
		const uint16_t next = uint16_t(segments + 2 + (i + 1) % segments);
		indices.push_back(centerIndex);
		indices.push_back(current);
		indices.push_back(next);
	}
}

// ---------------------------------------------------------------------------
// Application state.
// ---------------------------------------------------------------------------

enum class Projection {
	perspective,
	orthographic,
};

struct Scene {
	Projection projection = Projection::perspective;
	float fieldOfView = 60.0f;	 // degrees
	float orthographicSize = 3.0f; // half-height of the orthographic volume

	float rotationX = 20.0f;	// degrees
	float rotationY = 30.0f;
	float rotationZ = 0.0f;

	float positionX = 0.0f;
	float positionY = 0.0f;
	float positionZ = 0.0f;

	bool autoRotate = true;
	float autoRotateSpeed = 40.0f; // degrees per second

	bool showDemoWindow = false;

	double lastTime = 0.0;
};

// Uniform buffer layout, must match the shader.
struct UniformBufferObject {
	Mat4 model;
	Mat4 view;
	Mat4 projection;
};

struct VertexBuffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
};

Scene scene;

VertexBuffer vertexBuffer;
VertexBuffer indexBuffer;

VkBuffer uniformBuffer = VK_NULL_HANDLE;
VmaAllocation uniformAllocation = VK_NULL_HANDLE;
UniformBufferObject* uniformMapped = nullptr;

VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

VkShaderModule vertexShader = VK_NULL_HANDLE;
VkShaderModule fragmentShader = VK_NULL_HANDLE;

VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
VkDescriptorSet descriptorSet = VK_NULL_HANDLE;

std::vector<Vertex> coneVertices;
std::vector<uint16_t> coneIndices;

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

std::vector<char> readFile(const std::string& path) {
	std::ifstream file(path, std::ios::ate | std::ios::binary);
	if (!file) {
		std::cerr << "Failed to open shader file: " << path << '\n';
		return {};
	}

	const std::streampos size = file.tellg();
	if (size <= 0) {
		std::cerr << "Shader file is empty: " << path << '\n';
		return {};
	}

	const size_t byteCount = size_t(size);
	std::vector<char> data(byteCount);
	file.seekg(0);
	file.read(data.data(), size);
	return data;
}

VkShaderModule createShaderModule(const std::string& path) {
	const std::vector<char> code = readFile(path);
	if (code.empty()) {
		return VK_NULL_HANDLE;
	}

	const VkShaderModuleCreateInfo create = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = code.size(),
		.pCode = reinterpret_cast<const uint32_t*>(code.data()),
	};

	VkShaderModule result = VK_NULL_HANDLE;
	if (vkCreateShaderModule(context.device, &create, nullptr, &result) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan shader module from " << path << '\n';
		return VK_NULL_HANDLE;
	}

	return result;
}

// Creates a host-visible buffer and maps it, so the CPU can write to it
// directly (convenient for the uniform buffer and small static meshes).
bool createMappedBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VertexBuffer& result) {
	const VkBufferCreateInfo create = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
				 VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	if (vmaCreateBuffer(context.allocator, &create, &allocation, &result.buffer,
						&result.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan buffer of " << size << " bytes\n";
		return false;
	}

	return true;
}

bool createDescriptorSet() {
	const VkDescriptorPoolSize poolSize = {
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
	};

	const VkDescriptorPoolCreateInfo pool = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = 1,
		.pPoolSizes = &poolSize,
	};

	if (vkCreateDescriptorPool(context.device, &pool, nullptr, &descriptorPool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor pool\n";
		return false;
	}

	const VkDescriptorSetAllocateInfo allocate = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptorPool,
		.descriptorSetCount = 1,
		.pSetLayouts = &descriptorSetLayout,
	};

	if (vkAllocateDescriptorSets(context.device, &allocate, &descriptorSet) != VK_SUCCESS) {
		std::cerr << "Failed to allocate Vulkan descriptor set\n";
		return false;
	}

	const VkDescriptorBufferInfo bufferInfo = {
		.buffer = uniformBuffer,
		.offset = 0,
		.range = sizeof(UniformBufferObject),
	};

	const VkWriteDescriptorSet write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = descriptorSet,
		.dstBinding = 0,
		.dstArrayElement = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &bufferInfo,
	};

	vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);

	return true;
}

bool createGraphicsPipeline() {
	vertexShader = createShaderModule(std::string(SHADER_DIR) + "/cone.vert.spv");
	fragmentShader = createShaderModule(std::string(SHADER_DIR) + "/cone.frag.spv");
	if (vertexShader == VK_NULL_HANDLE || fragmentShader == VK_NULL_HANDLE) {
		return false;
	}

	// Descriptor set layout: a single uniform buffer with the matrices.
	{
		const VkDescriptorSetLayoutBinding binding = {
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
		};

		const VkDescriptorSetLayoutCreateInfo layout = {
			.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
			.bindingCount = 1,
			.pBindings = &binding,
		};

		if (vkCreateDescriptorSetLayout(context.device, &layout, nullptr,
										&descriptorSetLayout) != VK_SUCCESS) {
			std::cerr << "Failed to create Vulkan descriptor set layout\n";
			return false;
		}
	}

	{
		const VkPipelineLayoutCreateInfo layout = {
			.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
			.setLayoutCount = 1,
			.pSetLayouts = &descriptorSetLayout,
		};

		if (vkCreatePipelineLayout(context.device, &layout, nullptr, &pipelineLayout) !=
		   VK_SUCCESS) {
			std::cerr << "Failed to create Vulkan pipeline layout\n";
			return false;
		}
	}

	const VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertexShader,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragmentShader,
			.pName = "main",
		},
	};

	// Vertex input: position, normal and color, interleaved in one buffer.
	const VkVertexInputBindingDescription binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, normal),
		},
		{
			.location = 2,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, color),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertexInput = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 3,
		.pVertexAttributeDescriptions = attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo inputAssembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		.primitiveRestartEnable = VK_FALSE,
	};

	// The viewport and the scissor are dynamic: their size changes with the
	// window, and we do not want to recreate the pipeline on every resize.
	const VkDynamicState dynamicStates[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamicState = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamicStates,
	};

	const VkPipelineViewportStateCreateInfo viewport = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.depthClampEnable = VK_FALSE,
		.rasterizerDiscardEnable = VK_FALSE,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.depthBiasEnable = VK_FALSE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
		.sampleShadingEnable = VK_FALSE,
	};

	const VkPipelineDepthStencilStateCreateInfo depthStencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
		.depthBoundsTestEnable = VK_FALSE,
		.stencilTestEnable = VK_FALSE,
	};

	const VkPipelineColorBlendAttachmentState blendAttachment = {
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
						  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo colorBlending = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.logicOpEnable = VK_FALSE,
		.attachmentCount = 1,
		.pAttachments = &blendAttachment,
	};

	const VkGraphicsPipelineCreateInfo create = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertexInput,
		.pInputAssemblyState = &inputAssembly,
		.pViewportState = &viewport,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depthStencil,
		.pColorBlendState = &colorBlending,
		.pDynamicState = &dynamicState,
		.layout = pipelineLayout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};

	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &create, nullptr,
								  &pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan graphics pipeline\n";
		return false;
	}

	return true;
}

void destroyPipelineResources() {
	if (pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, pipeline, nullptr);
		pipeline = VK_NULL_HANDLE;
	}
	if (pipelineLayout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
		pipelineLayout = VK_NULL_HANDLE;
	}
	if (descriptorSetLayout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, descriptorSetLayout, nullptr);
		descriptorSetLayout = VK_NULL_HANDLE;
	}
	if (vertexShader != VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, vertexShader, nullptr);
		vertexShader = VK_NULL_HANDLE;
	}
	if (fragmentShader != VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, fragmentShader, nullptr);
		fragmentShader = VK_NULL_HANDLE;
	}
}

void updateMatrices() {
	// Model: rotate the cone around its own center, then move it.
	Mat4 model = translation(scene.positionX, scene.positionY, scene.positionZ);
	model = multiply(model, rotationZ(degreesToRadians(scene.rotationZ)));
	model = multiply(model, rotationY(degreesToRadians(scene.rotationY)));
	model = multiply(model, rotationX(degreesToRadians(scene.rotationX)));

	// View: the camera sits on the +Z axis and looks towards the origin.
	const Mat4 view = translation(0.0f, 0.0f, -7.0f);

	// Projection: chosen dynamically in the UI.
	const float aspect =
		float(context.swapchain_extent.width) / float(context.swapchain_extent.height);

	Mat4 projection;
	if (scene.projection == Projection::perspective) {
		projection = perspective(degreesToRadians(scene.fieldOfView), aspect, 0.1f, 100.0f);
	} else {
		const float halfHeight = scene.orthographicSize;
		const float halfWidth = halfHeight * aspect;
		// Symmetric depth range keeps the cone (z ~ -7 in view space) well
		// inside the clip volume for either near/far sign convention.
		projection = orthographic(-halfWidth, halfWidth, -halfHeight, halfHeight,
								  -100.0f, 100.0f);
	}

	uniformMapped->model = model;
	uniformMapped->view = view;
	uniformMapped->projection = projection;

}

} // namespace

bool initialize() {
	if (!createGraphicsPipeline()) {
		destroyPipelineResources();
		return false;
	}

	// Vertex and index buffers of the cone (small static meshes are fine in
	// host-visible memory, mapped once and filled from the CPU).
	buildCone(coneVertices, coneIndices);

	if (!createMappedBuffer(VkDeviceSize(coneVertices.size() * sizeof(Vertex)),
							VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertexBuffer)) {
		destroyPipelineResources();
		return false;
	}

	{
		void* data = nullptr;
		vmaMapMemory(context.allocator, vertexBuffer.allocation, &data);
		std::memcpy(data, coneVertices.data(), coneVertices.size() * sizeof(Vertex));
		vmaUnmapMemory(context.allocator, vertexBuffer.allocation);
	}

	if (!createMappedBuffer(VkDeviceSize(coneIndices.size() * sizeof(uint16_t)),
							VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indexBuffer)) {
		destroyPipelineResources();
		return false;
	}

	{
		void* data = nullptr;
		vmaMapMemory(context.allocator, indexBuffer.allocation, &data);
		std::memcpy(data, coneIndices.data(), coneIndices.size() * sizeof(uint16_t));
		vmaUnmapMemory(context.allocator, indexBuffer.allocation);
	}

	// Uniform buffer with the model/view/projection matrices.
	{
		const VkBufferCreateInfo create = {
			.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
			.size = sizeof(UniformBufferObject),
			.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
			.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		};

		const VmaAllocationCreateInfo allocation = {
			.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
					 VMA_ALLOCATION_CREATE_MAPPED_BIT,
			.usage = VMA_MEMORY_USAGE_AUTO,
		};

		if (vmaCreateBuffer(context.allocator, &create, &allocation, &uniformBuffer,
							&uniformAllocation, nullptr) != VK_SUCCESS) {
			std::cerr << "Failed to create Vulkan uniform buffer\n";
			destroyPipelineResources();
			return false;
		}

		vmaMapMemory(context.allocator, uniformAllocation,
					 reinterpret_cast<void**>(&uniformMapped));
	}

	if (!createDescriptorSet()) {
		destroyPipelineResources();
		return false;
	}

	updateMatrices();
	scene.lastTime = 0.0;

	return true;
}

void shutdown() {
	auto& ctx = context;

	vkQueueWaitIdle(ctx.graphics_queue);

	if (descriptorPool != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(ctx.device, descriptorPool, nullptr);
		descriptorPool = VK_NULL_HANDLE;
	}
	descriptorSet = VK_NULL_HANDLE;

	if (uniformBuffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(ctx.allocator, uniformBuffer, uniformAllocation);
		uniformBuffer = VK_NULL_HANDLE;
		uniformAllocation = VK_NULL_HANDLE;
		uniformMapped = nullptr;
	}

	if (vertexBuffer.buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(ctx.allocator, vertexBuffer.buffer, vertexBuffer.allocation);
		vertexBuffer = {};
	}
	if (indexBuffer.buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(ctx.allocator, indexBuffer.buffer, indexBuffer.allocation);
		indexBuffer = {};
	}

	destroyPipelineResources();
}

void update(double time) {
	const double deltaTime = scene.lastTime == 0.0 ? 0.0 : time - scene.lastTime;
	scene.lastTime = time;

	if (scene.autoRotate) {
		scene.rotationY = std::fmod(scene.rotationY + scene.autoRotateSpeed * float(deltaTime),
									360.0f);
	}

	updateMatrices();

	ImGui::SetNextWindowSize(ImVec2(360, 0), ImGuiCond_FirstUseEver);
	if (ImGui::Begin("Lab 1: Cone")) {
		if (ImGui::BeginCombo("Projection",
							  scene.projection == Projection::perspective ? "Perspective"
																		   : "Orthographic")) {
			if (ImGui::Selectable("Perspective", scene.projection == Projection::perspective)) {
				scene.projection = Projection::perspective;
			}
			if (ImGui::Selectable("Orthographic", scene.projection == Projection::orthographic)) {
				scene.projection = Projection::orthographic;
			}
			ImGui::EndCombo();
		}

		if (scene.projection == Projection::perspective) {
			ImGui::SliderFloat("FOV", &scene.fieldOfView, 20.0f, 140.0f, "%.0f deg");
		} else {
			ImGui::SliderFloat("Ortho size", &scene.orthographicSize, 1.0f, 10.0f, "%.1f");
		}

		ImGui::SeparatorText("Transformation");

		ImGui::SliderFloat("Rotation X", &scene.rotationX, 0.0f, 360.0f, "%.0f deg");
		ImGui::SliderFloat("Rotation Y", &scene.rotationY, 0.0f, 360.0f, "%.0f deg");
		ImGui::SliderFloat("Rotation Z", &scene.rotationZ, 0.0f, 360.0f, "%.0f deg");

		ImGui::SliderFloat("Position X", &scene.positionX, -4.0f, 4.0f);
		ImGui::SliderFloat("Position Y", &scene.positionY, -4.0f, 4.0f);
		ImGui::SliderFloat("Position Z", &scene.positionZ, -4.0f, 4.0f);

		ImGui::Checkbox("Auto rotation", &scene.autoRotate);
		if (scene.autoRotate) {
			ImGui::SliderFloat("Speed", &scene.autoRotateSpeed, 0.0f, 360.0f, "%.0f deg/s");
		}

		ImGui::SeparatorText("Info");
		ImGui::Text("Vertices: %zu", coneVertices.size());
		ImGui::Text("Indices: %zu", coneIndices.size());
		ImGui::Text("Window: %u x %u", context.swapchain_extent.width,
					context.swapchain_extent.height);

		ImGui::Checkbox("ImGui demo window", &scene.showDemoWindow);
	}
	ImGui::End();

	if (scene.showDemoWindow) {
		ImGui::ShowDemoWindow();
	}
}

void render(const graphics::internal::FrameData& fd) {
	auto& ctx = context;

	vkResetCommandBuffer(fd.command_buffer, 0);

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	if (vkBeginCommandBuffer(fd.command_buffer, &begin) != VK_SUCCESS) {
		std::cerr << "Failed to begin Vulkan command buffer\n";
		return;
	}

	const VkClearValue clearValues[] = {
		{.color = {0.05f, 0.06f, 0.09f, 1.0f}},
		{.depthStencil = {1.0f, 0}},
	};

	const VkRenderPassBeginInfo renderPassBegin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = ctx.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = {{0, 0}, ctx.swapchain_extent},
		.clearValueCount = 2,
		.pClearValues = clearValues,
	};

	vkCmdBeginRenderPass(fd.command_buffer, &renderPassBegin, VK_SUBPASS_CONTENTS_INLINE);

	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	// The viewport follows the swapchain size (dynamic state).
	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = float(ctx.swapchain_extent.width),
		.height = float(ctx.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);

	const VkRect2D scissor = {{0, 0}, ctx.swapchain_extent};
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
							0, 1, &descriptorSet, 0, nullptr);

	const VkBuffer vertexBuffers[] = {vertexBuffer.buffer};
	const VkDeviceSize offsets[] = {0};
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, vertexBuffers, offsets);

	vkCmdBindIndexBuffer(fd.command_buffer, indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT16);

	vkCmdDrawIndexed(fd.command_buffer, uint32_t(coneIndices.size()), 1, 0, 0, 0);

	vkCmdEndRenderPass(fd.command_buffer);

	if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
		std::cerr << "Failed to end Vulkan command buffer\n";
	}
}

} // namespace application