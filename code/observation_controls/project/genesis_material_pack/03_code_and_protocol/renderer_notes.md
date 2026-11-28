# Genesis 1.3.3 Rasterizer: source inspection and chosen route
Source root: ~/miniforge3/envs/genesis_sim2/lib/python3.10/site-packages/genesis/ (read-only).
This note distinguishes source evidence from <node> runtime checks, which the coordinator records separately.

- options/surfaces.py: Default aliases BSDF; Rough/Smooth are Plastic with roughness defaults 1/.1 and ior=1.5.
- Metal defaults roughness=.1; its metal_type is a ray-tracing material label, not a raster metallic-factor assignment.
- Plastic defaults ior=1; explicit roughness/opacity are accepted surface shortcuts.
- Glass routes color to specular_texture, defaults roughness=0 and ior=1.5, and has no opacity_texture.
- Glass's opacity shortcut therefore has no effect; its alpha is discarded by check_dim(3).
- Glass transmission/subsurface/ior are not used by the raster shader; genuine refraction is unavailable here.
- utils/mesh.py:351 surface_uvs_to_trimesh_visual packs base color + opacity into RGBA.
- With an image and UV, that conversion produces trimesh SimpleMaterial; otherwise it produces vertex colors.
- That conversion does not forward native scalar metallic/roughness or metallic/roughness/normal image maps.
- ext/pyrender/mesh.py:248–314 maps vertex colors to metallic=.2, roughness=.8; SimpleMaterial roughness comes from Ns.
- Consequently selecting native Metal/Glass/Plastic/Rough/Smooth/Default alone does not reliably realize their intended PBR distinctions.
- Native diffuse maps do work with UV; without UV utils/mesh.py falls back to the texture's mean color.
- utils/mesh.py:create_box/create_cylinder return primitive trimeshes without a UV atlas.

Generator route:
- Add precisely the reference gs.morphs.Box/Cylinder with visualization=False, same rigid material and solver options.
- Append ONE RigidVisGeom to its existing link with link._add_vgeom, before scene.build(); no second rigid entity.
- This private Genesis 1.3.3 API changes visual geometry only. The primitive collision geom/type/data is asserted and archived.
- Collision topology, geom parameters, and solver settings are identical across all six classes within each shape.
- Initial reference rho=1000 is retained; set_mass sets the desired mass and scales inertia; measured mass is archived.
- The provided centered OBJ has UV and identical analytic dimensions; its visual vertices/bounds/hash are archived.
- gs.Mesh(mesh=...,surface=...,uvs=...) retains explicitly authored trimesh PBRMaterial without from_trimesh's surface rewrite.
- PBRMaterial specifies precoloured diffuse image, metallicFactor, roughnessFactor and baseColorFactor alpha.
- All six semantic surface types use this explicit raster route; requested type and ior remain metadata.
- ior is recorded with ior_effective=false. Glass is an alpha-blended glossy approximation, not refractive glass.
- Optional normal_texture_file and metallic_roughness_texture_file are passed directly to the raster PBR material.
- Combined input maps use glTF G=roughness/B=metallic; material.py:455 + utils.py:81 pack G/B into shader R/G.
- Roughness in the shader is clamped to at least .04; maps require the UV atlas.
- No extra light or reflection environment is added; reference background, ground, default lighting/cameras are retained.

Alpha, shadow and mask evidence:
- ext/pyrender/mesh.py:287 maps trimesh PBRMaterial to MetallicRoughnessMaterial and currently forces alphaMode=BLEND.
- With alpha<1, jit_render.py:605 uses SRC_ALPHA/ONE_MINUS_SRC_ALPHA; transparent meshes are sorted behind opaque meshes.
- This is raster alpha compositing with depth/culling, not physical transmission or multilayer refraction.
- jit_render.py:736 and :857 exclude transparent meshes from directional/point shadow maps: glass does not cast its own shadow.
- Opaque objects retain ordinary default shadow behavior; no shadow/lighting options are changed.
- jit_render.py:630 and shaders/segmentation.frag use opaque entity-ID colors; segmentation disables GL_BLEND.
- Thus glass's target_mask is its whole visible silhouette, independent of RGB alpha (occlusion still applies).
- Source warns GL_BLEND may be nondeterministic on Nvidia; states are shared bytes across cameras regardless of RGB variation.

Runtime acceptance: all120 full-trial videos passed masks/motion/mass checks; all24 A trajectories share byte-identical multiview states.
No collision-mesh route is used, so the task's changed-collision baseline requirement does not apply.
--primitive-visual supports an optional exact-reference appearance/control trajectory probe without changing collision.

Device accounting: EGLPlatform's default selects the first working queried EGL device, independent of CUDA_VISIBLE_DEVICES.
Generator records actual GL_RENDERER/vendor, selected EGL DRM/PCI and own-PID NVML compute+graphics devices.
renderer_probe.py attempts contexts only on positively UUID/PCI-matched allocated CUDA devices or explicitly identified Mesa software.
LP_NUM_THREADS=2 bounds Mesa software workers; GPU scaling estimates must use the measured backend and per-device PID telemetry.
Without pynvml, resource telemetry uses nvidia-smi -q -x XML and keeps only this PID's C/G records, deduplicating each device's memory.
EGL no-DRM identities use EGL_NV_device_cuda's returned CUDA handle -> UUID/PCI metadata; context trials require visible UUID/PCI agreement.
Handle compatibility is specified by Khronos: https://registry.khronos.org/EGL/extensions/NV/EGL_NV_device_cuda.txt (section 3.2).
Production generator now binds EGL_DEVICE_ID before the first scene by exact native EGL_NV_device_cuda -> current CUDA UUID match.
An inherited explicit EGL index must match that verified native index; missing/ambiguous matches fail without software/unknown fallback.
Post-build actual context UUID is checked again; process, timing and episode metadata preserve the binding proof. Visual parameters are unchanged.
Four native Box visual controls match all65 positions exactly (max difference0m); glass masks match opaque controls at every frame (IoU1).
Final trials verified CUDA/EGL UUID agreement on each of the four allocated H100s; details in resume_and_device_validation.json.
