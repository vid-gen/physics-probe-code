"""Dataset readers, manifest building, splitting and physics audits.

Available:

* ``movi_download`` -- streams the MOVi-A frame-0 subset from the public Kubric
  GCS bucket; runs in the dedicated TensorFlow reader environment;
* ``collision_sim`` -- PyBullet simulator for the counterfactual collision
  dataset (plan section 3.3);
* ``render_blender`` -- the Blender/Cycles side of the generator; runs *inside*
  Blender and imports nothing from this package;
* ``generate_kubric`` -- orchestration, per-video metadata and the frame-level
  manifest;
* ``audit`` -- physics and counterfactual-pixel audits A-E (plan section 3.3.9).

Planned modules (later stages): ``movi_reader``, ``physionpp_reader``,
``split``.
"""
