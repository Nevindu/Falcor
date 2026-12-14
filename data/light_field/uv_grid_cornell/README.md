# Cornell with the original numbered UV-grid texture

These variants derive from `Reservoir-Splatting/data/restir_pt_scenes/CornellBoxTextured.pyscene`.
They preserve its geometry, UV coordinates, white base-color factors, texture image,
camera, and nominal light emission (85, 60, 20). The same numbered texture covers
all seven non-emissive surfaces. These are separate from the earlier patterned
scenes in `../textured_cornell/`; those scenes and benchmark inputs remain intact.

| Scene | Non-light material |
|---|---|
| `cornell_uv_diffuse.pyscene` | PBRTDiffuseMaterial, purely Lambertian |
| `cornell_uv_glossy.pyscene` | StandardMaterial, GGX specular plus Disney diffuse, roughness 0.20, metallic 0, IOR 1.5 |

Both variants require the existing verified emission-only StandardMaterial shader
override for the light. Setting `LF_GLOSSY_EMISSION_ONLY_LIGHT=1` alone does not
install it. This follows the same light policy as the earlier diffuse/glossy
benchmarks: zero scattering on the emitter, unchanged emission.

For subsequent rendering, use a fresh private runtime on D: and the override
implemented in `Falcor/tests/light_field/render_quilt_glossy_reference.py`.
Do not run that historical controller directly: it contains old output paths.
The frozen runtime from
`D:/Falcor9-Benchmarks/cornell-textured-glossy-ssa8-matched-pt/20261108T224353371292Z/runtime`
already contains this override and can be copied into a newly allocated run.
Snapshot this entire scene directory so its relative texture path remains valid.

`scene-provenance.json` records the source and texture hashes and static checks.
No new renderer run is part of creating these assets.
