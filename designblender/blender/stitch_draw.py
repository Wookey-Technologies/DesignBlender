# SPDX-License-Identifier: Apache-2.0
"""All Pattern Editor thread in one batch, with a thin contrasting halo."""
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

_shader = None


def shader():
    global _shader
    if _shader is None:
        interface = gpu.types.GPUStageInterfaceInfo('thread_row')
        interface.smooth('VEC2', 'uv')
        interface.flat('VEC4', 'tint')
        interface.flat('FLOAT', 'radius')
        interface.flat('FLOAT', 'extent')
        interface.flat('FLOAT', 'selected')
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant('MAT4', 'ModelViewProjectionMatrix')
        info.push_constant('VEC2', 'viewportSize')
        info.push_constant('FLOAT', 'pixelSize')
        info.push_constant('FLOAT', 'uiScale')
        for index, (kind, name) in enumerate((('VEC2', 'a'), ('VEC2', 'b'), ('VEC2', 'corner'),
                ('VEC4', 'color'), ('FLOAT', 'thickness'), ('FLOAT', 'chosen'))):
            info.vertex_in(index, kind, name)
        info.vertex_out(interface)
        info.fragment_out(0, 'VEC4', 'fragColor')
        info.vertex_source('''
            void main() {
                vec4 p = ModelViewProjectionMatrix * vec4(a, 0.0, 1.0);
                vec4 q = ModelViewProjectionMatrix * vec4(b, 0.0, 1.0);
                vec2 delta = (q.xy / q.w - p.xy / p.w) * viewportSize * 0.5;
                extent = max(length(delta), 0.0001);
                vec2 along = delta / extent;
                vec2 across = vec2(-along.y, along.x);
                radius = clamp(thickness / pixelSize * 0.5, 0.45, 1.5) * uiScale;
                float pad = radius + 1.2 * uiScale;
                uv = vec2(corner.x * (extent + 2.0 * pad) - pad, corner.y * pad);
                vec2 shift = along * uv.x + across * uv.y;
                gl_Position = vec4((p.xy / p.w + shift * 2.0 / viewportSize), 0.0, 1.0);
                tint = color;
                selected = chosen;
            }
        ''')
        info.fragment_source('''
            void main() {
                float distance = length(vec2(uv.x - clamp(uv.x, 0.0, extent), uv.y));
                float edge = radius + 0.9 * uiScale;
                float alpha = 1.0 - smoothstep(edge - 0.6, edge + 0.3, distance);
                float middle = 1.0 - smoothstep(radius - 0.45, radius + 0.25, distance);
                float light = dot(tint.rgb, vec3(0.2126, 0.7152, 0.0722));
                vec3 halo = light < 0.3 ? vec3(0.8) : vec3(0.025);
                halo = mix(halo, vec3(1.0, 0.55, 0.1), selected);
                fragColor = vec4(mix(halo, tint.rgb, middle), alpha * tint.a * min(1.0, 0.65 + extent * 0.1));
            }
        ''')
        _shader = gpu.shader.create_from_info(info)
    return _shader


def batch(parts, units):
    positions = np.concatenate([p[0] for p in parts])
    thickness = np.concatenate([p[1] for p in parts])
    colors = np.concatenate([p[2] for p in parts])
    chosen = np.concatenate([p[3] for p in parts])
    corners = np.array([(0, -1), (1, -1), (1, 1), (0, -1), (1, 1), (0, 1)], np.float32)
    def repeat(values):
        return np.repeat(values, 6, axis=0).astype(np.float32)
    rgb = np.where(colors <= .0031308, colors*12.92, 1.055*np.maximum(colors, 0)**(1/2.4)-.055)
    rgba = np.column_stack((rgb, np.ones(len(rgb))))
    program = shader()
    return program, batch_for_shader(program, 'TRIS', {
        'a': repeat(positions[:, 0] * units), 'b': repeat(positions[:, 1] * units),
        'corner': np.tile(corners, (len(positions), 1)), 'color': repeat(rgba),
        'thickness': repeat(thickness), 'chosen': repeat(chosen)}), (1, 1, 1, 1), 0, None, None


def draw(program, batch, viewport, pixel_size, scale):
    program.bind()
    program.uniform_float('ModelViewProjectionMatrix', gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
    program.uniform_float('viewportSize', viewport)
    program.uniform_float('pixelSize', pixel_size)
    program.uniform_float('uiScale', scale)
    batch.draw(program)
