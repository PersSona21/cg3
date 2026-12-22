#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec3 world_position;
layout(location = 1) out vec3 world_normal;
layout(location = 2) out vec2 uv;

void main() {
	vec4 world = scene.model * vec4(in_position, 1.0);
	world_position = world.xyz;
	uv = in_uv;
	world_normal = transpose(inverse(mat3(scene.model))) * in_normal;
	gl_Position = scene.view_projection * world;
}
