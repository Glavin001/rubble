"""Recover per-primitive finishes for recorded kit meshes, keeping part selection intact."""
import json
import struct


def finishes(path, scene, mesh):
    """Check the GLB's exact triangle order before using its material boundaries.

    The recorder's fallback colours collapse e.g. all lamp details to one class.
    The kit exports one constant tint per connected detail. Run-length encode
    those bands within each part, without touching the recorded vertex stream.
    """
    import numpy as np

    buf = path.read_bytes()
    size = struct.unpack_from('<I', buf, 12)[0]
    g = json.loads(buf[20:20 + size])
    data = 28 + size

    def read(index):
        acc = g['accessors'][index]
        view = g['bufferViews'][acc['bufferView']]
        offset = data + view.get('byteOffset', 0) + acc.get('byteOffset', 0)
        width = {'SCALAR': 1, 'VEC3': 3, 'VEC4': 4}[acc['type']]
        dtype = {5123: '<u2', 5125: '<u4', 5126: '<f4'}[acc['componentType']]
        return np.frombuffer(buf, dtype, width * acc['count'], offset).reshape(-1, width)

    nv = struct.unpack_from('<I', mesh)[0]
    triangles = np.frombuffer(mesh, '<u4', offset=8 + 12 * nv)
    models = {m['name']: m for m in g['meshes']}
    result = {}
    cursor = 0
    for label, start, count in scene['pieces']:
        name = label.split(':')[-1]
        offset = start
        spans = []
        for prim in models[name]['primitives']:
            idx = read(prim['indices']).reshape(-1).astype('int64')
            if not np.array_equal(triangles[cursor:cursor+len(idx)], idx + offset):
                raise ValueError(f"{name} triangle order differs from {path}")
            attrs = prim['attributes']
            offset += g['accessors'][attrs['POSITION']]['count']
            cursor += len(idx)
            mat = g['materials'][prim['material']]
            pbr = mat['pbrMetallicRoughness']
            rgb = np.array(pbr['baseColorFactor'][:3])
            rough = pbr['roughnessFactor']
            metal = pbr['metallicFactor']
            coat = mat.get('extensions', {}).get('KHR_materials_clearcoat', {}).get('clearcoatFactor', 0)
            if mat['name'] in ('chrome', 'lamp_emissive'):
                rough = max(.18, rough)
                coat = .55
            runs = [0, len(idx)]
            colors = None
            if 'COLOR_0' in attrs:
                colors = read(attrs['COLOR_0'])[idx, :3]
                breaks = np.flatnonzero(np.any(colors[1:] != colors[:-1], axis=1)) + 1
                if np.any(breaks % 3):
                    raise ValueError(f"{name} has a gradient inside a triangle")
                runs = [0, *map(int, breaks), len(idx)]
            for a, b in zip(runs, runs[1:]):
                color = rgb if colors is None else rgb * colors[a]
                alpha = pbr['baseColorFactor'][3] if mat.get('alphaMode') == 'BLEND' else 1.
                # Keep emitters identifiable within a mixed-material housing.
                light = .42 if mat['name'] == 'lamp_emissive' else 0
                values = [*color, rough, metal, coat, light, alpha]
                spans.append([b-a, *[round(float(x), 5) for x in values]])
        if offset != start + count:
            raise ValueError(f"{name} does not match the recorded flexbody")
        if not name.startswith('glass_'):
            result[name] = spans
    if cursor != len(triangles):
        raise ValueError('Incomplete material mapping')
    return result
