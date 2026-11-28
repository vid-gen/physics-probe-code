Readout heads, Genesis friction batch, model cosmos25_2b (paper_runs_20261106_layerwise)
sigma: t671 (None = no noise level; LTX/Cosmos use sigma* = t671 from the previous round)
layers: 28 transformer blocks; axis from t671/blocks.0 to t671/blocks.27.
LAYER NUMBERING: `layer` = 1-based block index (blocks.i -> i+1; DINOv3 Lnn -> nn; VGGT Lk -> aggregator block-pair k);
  layer 0 = VGGT 'enc' (patch-encoder output).  Arrays are stacked along the axis order (`idx`, 0-based).
  NOTE: the previous round's Genesis heads used 1-based POSITION numbers (setting.layer = idx+1 on that round's axis).
ridge/<task>_<seed>_pca16_ordered_target/
  layer_preprocessing.npz : pp_mean (L,D), pp_scale (L,D), components (L,16,D)  -- train+val refit (torch fp64 SVD)
  <target>/layer_heads.npz : per-layer ridge refit on train+val: alpha (L), mean (L,16), intercept, weight (L,16)
       prediction = ((x - pp_mean)/pp_scale) @ components.T ; y = (z - mean) @ weight + intercept
  <target>/locked_head.npz, predictions.npz, summary.json : val-selected layer (previous-round format; setting.layer = idx+1)
  feature_axis.json : axis names + layer numbers
mlp/friction_<seed>/
  layer_preprocessing.npz : numpy Representation(pca16) on train+val per layer (pp_mean, pp_scale, components, layer, axis)
  <target>/layer_heads_mlp.npz       : val-selected (wd, epochs) per layer, refit on train+val: 0.weight (L,128,16), 0.bias,
                                        2.weight (L,1,128), 2.bias, label_mean, label_scale, wd, epochs, init_seed, layer
  <target>/layer_heads_mlp_fixed.npz : original fixed config (wd 0.01, 400 epochs)
       prediction = MLP(pad16(z)) * label_scale + label_mean, z as above with this folder's preprocessing (float32 net)
  <target>/predictions_<mlp|mlp_fixed>.npz : per-layer predictions for all 128 videos (L,128), truth, split, episode_id
  result.json : per-layer val/test numbers incl. the full (wd, epochs) validation grid
