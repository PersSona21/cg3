layout(std140, set = 0, binding = 0) uniform Scene {
	mat4 model;
	mat4 view_projection;
	vec4 eye;
	vec4 light_direction;
	vec4 light_color;
	vec4 ambient;
	vec4 albedo;
	vec4 specular;
} scene;
