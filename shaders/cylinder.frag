#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"

layout(location = 0) in vec3 world_position;
layout(location = 1) in vec3 world_normal;
layout(location = 2) in vec2 uv;
layout(set = 0, binding = 1) uniform sampler2D albedo_texture;

layout(location = 0) out vec4 out_color;

void main() {
	vec3 N = normalize(world_normal);
	vec3 L = -scene.light_direction.xyz;
	vec3 V = normalize(scene.eye.xyz - scene.eye.w * world_position);

	float diffuse = max(dot(N, L), 0.0);
	float specular = 0.0;
	if (diffuse > 0.0 && dot(N, V) > 0.0) {
		vec3 H = normalize(L + V);
		specular = pow(max(dot(N, H), 0.0), scene.specular.w);
	}

	vec3 albedo = texture(albedo_texture, uv).rgb;
	vec3 ambient = albedo * scene.ambient.rgb * scene.ambient.w;
	vec3 direct = albedo * diffuse + scene.specular.rgb * specular;
	out_color = vec4(ambient + scene.light_color.rgb * scene.light_direction.w * direct, 1.0);
}
