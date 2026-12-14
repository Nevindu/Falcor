# Textured Cornell variants

`cornell_diffuse_textured.pyscene` uses PBRTDiffuse Lambertian materials.
`cornell_glossy_textured.pyscene` uses StandardMaterial (GGX specular plus Disney diffuse), roughness 0.20, metallic 0, IOR 1.5.

Both use identical deterministic 512×512 sRGB base-color textures, with no baked lighting, normal maps, or roughness maps. Patterns include a checker floor, tiled ceiling, patterned walls, wood-like stripes on the tall box, and diagonal stripes on the short box. Geometry, original Cornell base colors, camera and light emission are preserved. Texture RGB contains the full colored albedo; these maps replace the constant base color.

The light must remain emission-only. Load these scenes through the recorded private runtime and launcher, not an arbitrary stock runtime: the scene checks `LF_GLOSSY_EMISSION_ONLY_LIGHT=1`, but setting that environment variable alone does not install the required emission-only shader.

Reference run:
`D:/Falcor9-Benchmarks/cornell-textured-reference-views/20261108T214730801201Z`

Launcher: `Falcor/tests/light_field/render_textured_cornell_views.py`.
The saved run contains the frozen shaders, scene/texture copies, configuration, material audits, source hashes and results. Native 4092×4092 quilts have 66 views and 18.409167 mm spacing. Views 0 and 32 are extracted at their exact 372×682 tile resolution. References use 4096 spp, six surface bounces, NEE/MIS/Russian roulette and double-precision accumulation, with ReSTIR, denoising and temporal reuse disabled. These are qualitative high-sample previews, not noise-qualified benchmark ground truth.
