#version 450

layout(location = 0) in vec3 inNormal;
layout(location = 1) in vec3 inColor;
layout(location = 2) in vec3 inPosition;

layout(location = 0) out vec4 outColor;

void main() {
	vec3 normal = normalize(inNormal);

	// Two directional lights for a bit of depth perception.
	vec3 lightDirection1 = normalize(vec3(0.6, 1.0, 0.8));
	vec3 lightDirection2 = normalize(vec3(-0.7, 0.3, -0.4));

	float diffuse1 = max(dot(normal, lightDirection1), 0.0);
	float diffuse2 = max(dot(normal, lightDirection2), 0.0);

	// Simple specular highlight from the main light.
	vec3 viewDirection = normalize(vec3(0.0, 0.0, 7.0) - inPosition);
	vec3 halfVector = normalize(lightDirection1 + viewDirection);
	float specular = pow(max(dot(normal, halfVector), 0.0), 32.0) * 0.4;

	const float ambient = 0.2;
	vec3 color = inColor * (ambient + 0.6 * diffuse1 + 0.2 * diffuse2) + vec3(specular);

	outColor = vec4(color, 1.0);
}