"""Animate an Annolid mouse .blend and export a skinned, groomed GLB.

Run from Blender's background CLI on a fresh alert or neutral twin generated
by create_blender_mouse_digital_twin.py. See docs/multi_species_digital_twins.md.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import tempfile

import bpy
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import create_blender_mouse_digital_twin as twin  # noqa: E402

FPS = 30
PERIOD = 4


def curve_data(obj):
    hair = obj.data
    points = np.empty((len(hair.points), 3), np.float32)
    radii = np.empty(len(points), np.float32)
    hair.attributes["position"].data.foreach_get("vector", points.ravel())
    hair.attributes["radius"].data.foreach_get("value", radii)
    n = len(hair.curves)
    return points.reshape(n, -1, 3), radii.reshape(n, -1)


def rig_whiskers(rig):
    """Separate the long mystacial fan on each cheek from lashes and brows."""
    source = bpy.data.objects["Mouse_Vibrissae"]
    points, radii = curve_data(source)
    roots = points[:, 0]
    # The generator emits five rows of 5, 6, 6, 6, 5 per side, then
    # microvibrissae, cheek hairs, brows and cilia. Keep these last groups still.
    fan = np.arange(len(roots)) % (len(roots) // 2) < 28
    groups = {
        "head": ~fan,
        "sweep.L": fan & (roots[:, 0] > 0),
        "sweep.R": fan & (roots[:, 0] < 0),
    }
    if any(groups[k].sum() != 28 for k in ("sweep.L", "sweep.R")):
        raise ValueError("Unexpected vibrissa topology. Regenerate the source twin.")
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    bones = rig.data.edit_bones
    for name in ("sweep.L", "sweep.R"):
        bone = bones.new(name)
        bone.head = Vector(roots[groups[name]].mean(axis=0))
        bone.tail = bone.head + Vector((0, 0.003, 0))
        bone.parent = bones["head"]
    bpy.ops.object.mode_set(mode="OBJECT")
    fans = []
    for name, mask in groups.items():
        obj = twin.create_hair_curves_object(
            f"Fan_{name}",
            points[mask].reshape(-1, 3),
            radii[mask].ravel(),
            points.shape[1],
            source.data.materials[0],
            source.users_collection[0],
        )
        obj.parent = rig
        obj.parent_type = "BONE"
        obj.parent_bone = name
        bone = rig.data.bones[name]
        rest = bone.matrix_local @ Matrix.Translation((0, bone.length, 0))
        obj.matrix_parent_inverse = rest.inverted()
        fans.append(obj)
    bpy.data.objects.remove(source, do_unlink=True)
    return fans


def investigate(rig):
    """Author a cyclic pose, leaving the pelvis, spine and all paw chains planted."""
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.render.fps_base = 1
    scene.frame_start, scene.frame_end = 0, FPS * PERIOD
    bones = rig.pose.bones
    for side in ("L", "R"):
        bones[f"sweep.{side}"].rotation_mode = "XYZ"
    base = {b.name: tuple(b.rotation_euler) for b in bones}

    def key(name, pitch=0, roll=0, yaw=0):
        bone = bones[name]
        bone.rotation_euler = tuple(
            a + math.radians(d) for a, d in zip(base[name], (pitch, roll, yaw))
        )
        bone.keyframe_insert(data_path="rotation_euler", frame=frame, group=name)

    def pulse(t, center, width):
        return math.exp(-(((t - center) / width) ** 2))

    for frame in range(scene.frame_start, scene.frame_end + 1):
        t = (frame % (FPS * PERIOD)) / FPS
        phase = math.tau * t / PERIOD
        sniff = pulse(t, 1.15, 0.54) + 0.78 * pulse(t, 2.93, 0.43)
        breath = math.sin(6 * phase)
        sweep = 19 * phase + 0.6 * math.sin(3 * phase)
        turn = 13 * math.sin(phase) - 5 * math.sin(2 * phase)
        dip = 13 * sniff - 4 * pulse(t, 2.15, 0.35)
        key("neck", 0.38 * dip + 0.5 * breath, yaw=0.40 * turn)
        key("head", 0.62 * dip + sniff * math.sin(sweep), 0.16 * turn, 0.60 * turn)
        for tag, sign, when in (("L", 1, 1.77), ("R", -1, 2.38)):
            flick = pulse(t, when, 0.074) - 0.4 * pulse(t, when + 0.12, 0.095)
            key(f"ear.{tag}", 14 * flick - 3 * sniff, sign * 8 * flick, -0.3 * turn)
            protract = sniff * (8 + 11 * math.sin(sweep + sign * 0.18))
            key(f"sweep.{tag}", yaw=-sign * (protract + 2 * breath))
        # Local Z is upright along the distal chain. Leave the sloped root alone.
        for i in range(5, 11):
            key(f"tail_{i:02}", yaw=(i - 3) * 0.93 * math.sin(phase - 0.29 * (i - 5)))
    rig.animation_data.action.name = "Investigate"
    scene.frame_set(0)


def web_material(name, rgb, roughness):
    mat = bpy.data.materials.new(name)
    tree = twin.enable_nodes(mat)
    shader = tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*rgb, 1)
    shader.inputs["Roughness"].default_value = roughness
    return mat


def mesh_object(name, rig, vertices, faces, colors, normals):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    mesh.shade_smooth()
    mesh.normals_split_custom_set_from_vertices(normals.tolist())
    tint = mesh.color_attributes.new(name="Coat", type="FLOAT_COLOR", domain="POINT")
    rgba = np.column_stack((colors, np.ones(len(colors)))).astype(np.float32)
    tint.data.foreach_set("color", rgba.ravel())
    mesh.materials.append(web_material(name, (1, 1, 1), 0.84))
    obj = bpy.data.objects.new(name, mesh)
    bpy.data.collections["Mouse_Digital_Twin"].objects.link(obj)
    obj.parent = rig
    obj.modifiers.new("Skin", "ARMATURE").object = rig
    return obj


def normalized(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def export_whiskers(rig, fans, strain):
    """Tapered triangular tubes stay visible edge-on and follow the cheek bones."""
    coords, radii = (np.concatenate(a) for a in zip(*(curve_data(f) for f in fans)))
    tangent = normalized(np.gradient(coords, axis=1))
    u = normalized(np.cross(tangent, [0, 0, 1]))
    v = np.cross(tangent, u)
    theta = np.arange(3)[:, None] * math.tau / 3
    normals = u[:, :, None] * np.cos(theta) + v[:, :, None] * np.sin(theta)
    verts = coords[:, :, None] + normals * radii[:, :, None, None] * 2.05
    idx = np.arange(verts.size // 3).reshape(verts.shape[:-1])[:, :-1]
    adjacent = np.roll(idx, -1, axis=2)
    faces = np.stack([idx, adjacent, adjacent + 3, idx + 3], axis=-1)
    pigment = np.linspace(
        strain["whisker_root"], strain["whisker_color"], coords.shape[1]
    )
    colors = np.broadcast_to(pigment[:, None], verts.shape)
    obj = mesh_object(
        "Whiskers",
        rig,
        verts.reshape(-1, 3),
        faces.reshape(-1, 4),
        colors.reshape(-1, 3),
        normals.reshape(-1, 3),
    )
    start = 0
    for fan in fans:
        end = start + len(fan.data.points) * 3
        obj.vertex_groups.new(name=fan.parent_bone).add(
            list(range(start, end)), 1, "REPLACE"
        )
        start = end


def consolidate_weights(body):
    """Keep head and neck blends continuous across the four-joint WebGL limit.

    Use overlapping smooth transitions along the spine with a height mask
    to isolate the head motion from the planted forelimbs. This reduced
    skin is specific to the investigation clip.
    """
    groups = body.vertex_groups

    groups.clear()
    for name in ("pelvis", "lumbar", "thorax", "neck", "head"):
        groups.new(name=name)

    for vert in body.data.vertices:
        # Coordinates in the generator's anterior / dorsal anatomy space.
        _, y, z = vert.co / twin.SCALE
        forward = -y
        upper = twin.smoothstep(-0.65, -0.26, z)
        head = upper * twin.smoothstep(1.52, 2.38, forward)
        neck = (upper - head) * twin.smoothstep(0.68, 1.91, forward)
        trunk = 1 - head - neck
        thorax = trunk * twin.smoothstep(-0.22, 1.12, forward)
        pelvis = (trunk - thorax) * (1 - twin.smoothstep(-1.42, 0.35, forward))
        lumbar = trunk - thorax - pelvis
        for group, weight in zip(groups, (pelvis, lumbar, thorax, neck, head)):
            if weight > 1e-6:
                group.add([vert.index], weight, "REPLACE")


def export_coat(rig, strain):
    """Sample native groom paths, inheriting skin weights and normals at each root."""
    body = bpy.data.objects["Mouse_Body_Mesh"]
    consolidate_weights(body)
    surface = body.data.vertices
    tree = KDTree(len(surface))
    for vert in surface:
        tree.insert(vert.co, vert.index)
    tree.balance()
    rng = np.random.default_rng(811)
    locks = []
    for layer, count in (
        ("Undercoat", 24000),
        ("GuardCoat", 35000),
        ("FacialDown", 21000),
        ("LimbSleeves", 5500),
        ("BacklitFlyaways", 2200),
    ):
        paths, _ = curve_data(bpy.data.objects["Mouse_Fur_" + layer])
        locks.append(
            paths[rng.choice(len(paths), min(count, len(paths)), replace=False)]
        )
    paths = np.concatenate(locks)
    n = len(paths)
    roots = paths[:, 0]
    nearest = [surface[tree.find(p)[1]] for p in roots]
    normals = np.array([vert.normal[:] for vert in nearest])
    # Follow the initial arc, then taper. Use smooth surface normals instead of
    # blade face normals to avoid sparkling as the camera orbits the subject.
    side = normalized(np.cross(paths[:, 2] - roots, normals))
    width = rng.uniform(0.000042, 0.000100, (n, 1))
    side *= width
    mid = paths[:, 2]
    vertices = np.stack(
        [
            roots - side,
            roots + side,
            mid - side * 0.57,
            mid + side * 0.57,
            paths[:, -1],
        ],
        axis=1,
    )
    faces = (
        np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4]]) + 5 * np.arange(n)[:, None, None]
    )
    belly = np.clip((-roots[:, 2:3] - 0.006) / 0.006, 0, 1)
    band = (
        np.array(strain["coat_mid"]) * (1 - belly)
        + np.array(strain["coat_belly"]) * belly
    )
    band *= rng.lognormal(-0.22, 0.43 if strain["is_agouti"] else 0.15, (n, 1))
    values = (
        [0.37, 0.37, 1, 1, 0.28] if strain["is_agouti"] else [0.78, 0.78, 1, 1, 1.1]
    )
    colors = np.clip(band[:, None] * np.array(values)[None, :, None], 0, 1)
    obj = mesh_object(
        "Field_coat",
        rig,
        vertices.reshape(-1, 3),
        faces.reshape(-1, 3),
        colors.reshape(-1, 3),
        np.repeat(normals, 5, axis=0),
    )
    groups = [obj.vertex_groups.new(name=g.name) for g in body.vertex_groups]
    for i, vert in enumerate(nearest):
        indices = list(range(5 * i, 5 * i + 5))
        for g in vert.groups:
            groups[g.group].add(indices, g.weight, "REPLACE")
    print(f"Transferred {n} groomed strands", flush=True)


def tissue_material(name, strain):
    """Bake the packed tissue channels into glTF base color, not raw RGB."""
    original = bpy.data.materials["Mat_Mouse_" + name]
    img = next(n.image for n in original.node_tree.nodes if n.type == "TEX_IMAGE")
    w, h = img.size
    data = np.empty((h, w, 4), np.float32)
    img.pixels.foreach_get(data.ravel())
    data = data[::2, ::2]
    r, g, b, _ = data.transpose(2, 0, 1)
    u = np.arange(0, w, 2, dtype=np.float32)[None, :] / w
    v = np.arange(0, h, 2, dtype=np.float32)[:, None] / h

    def mix(a, b, weight):
        t = np.clip(weight, 0, 1)[..., None]
        return a * (1 - t) + b * t

    if name == "Tail":
        dorsal = 0.5 + np.cos(math.tau * u) / 1.44
        base = mix(strain["tail_ventral"], strain["tail_dorsal"], dorsal)
        color = mix(base, (0.46, 0.09, 0.11), b * 0.32) * (0.06 + 0.94 * g[..., None])
    else:
        inner = name == "Ear_Inner"
        dist = np.hypot(u - 0.5, v - 0.16)
        base = mix(
            strain["ear_inner" if inner else "ear_outer"],
            strain["ear_outer" if inner else "ear_rim"],
            (dist - 0.22) / 0.58,
        )
        if inner:
            base = mix(
                base,
                (0.016, 0.005, 0.004),
                (0.155 - np.hypot(u - 0.5, v - 0.39)) / 0.11,
            )
        color = mix(
            base,
            strain["ear_vein"],
            0.78 * r + 0.56 * g if inner else 0.22 * r + 0.10 * g,
        )
        color = mix(color, strain["ear_rim"], (dist - 0.72) * 3)
    rgba = np.ones_like(data)
    # Byte-buffer Blender images take encoded values in the sRGB color space.
    linear = np.clip(color, 0.0, 1.0)
    rgba[..., :3] = np.where(
        linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055
    )
    mat = web_material("Web_" + name, (1, 1, 1), 0.7)
    tree = mat.node_tree
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = twin.pack_numpy_rgba_image(name, rgba, "sRGB")
    tree.links.new(
        tex.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"]
    )
    return mat


def export_web(rig, fans, strain, target):
    # Only the disposable export scene gets web materials and reduced geometry.
    export_coat(rig, strain)
    export_whiskers(rig, fans, strain)
    mouse = bpy.data.collections["Mouse_Digital_Twin"]
    base = np.array(strain["coat_mid"]) * (0.42 if strain["is_agouti"] else 0.83)
    replacements = {
        "BodySkin": (base, 0.91),
        "Cornea": (strain["eye_iris"], 0.075),
        "Iris": (strain["eye_iris"], 0.14),
        "Eyelid": (strain["eye_lid"], 0.37),
        "TearMeniscus": (strain["eye_lid"], 0.12),
        "PawSkin": (strain["paw_skin"], 0.63),
        "PawPad": (strain["paw_pad"], 0.49),
        "Claw": (strain["claw_color"], 0.35),
        "Mammary": (strain["paw_skin"], 0.58),
        "Mucosal": (strain["paw_pad"], 0.43),
    }
    materials = {
        "Mat_Mouse_" + k: web_material("Web_" + k, *v) for k, v in replacements.items()
    }
    for name in ("Tail", "Ear_Inner", "Ear_Outer"):
        materials["Mat_Mouse_" + name] = tissue_material(name, strain)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in mouse.objects:
        for slot in obj.material_slots:
            if slot.name in materials:
                slot.material = materials[slot.name]
        obj.select_set(True)
    for obj in bpy.data.collections["Annolid_Keypoints"].objects:
        obj.select_set(True)
    bpy.data.collections["Mouse_Pelage_And_Vibrissae"].hide_viewport = True
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / target.name
        result = bpy.ops.export_scene.gltf(
            filepath=str(path),
            export_format="GLB",
            use_selection=True,
            export_frame_range=True,
            export_animation_mode="ACTIVE_ACTIONS",
            export_vertex_color="ACTIVE",
            export_force_sampling=True,
        )
        if "FINISHED" not in result:
            raise RuntimeError(f"glTF export failed: {result}")
        os.replace(path, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strain", choices=twin.STRAINS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    rig = bpy.data.objects["Mouse_Rig"]
    if rig.animation_data or "sweep.L" in rig.data.bones:
        raise ValueError("Start from an unanimated Annolid Blender mouse")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = args.output_dir.resolve() / args.strain
    blend = base.with_suffix(".blend")
    if blend.resolve() == Path(bpy.data.filepath).resolve():
        raise ValueError("Use a separate destination for the animated twin")
    fans = rig_whiskers(rig)
    investigate(rig)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True, copy=True)
    export_web(rig, fans, twin.STRAINS[args.strain], base.with_suffix(".glb"))


if __name__ == "__main__":
    main()
