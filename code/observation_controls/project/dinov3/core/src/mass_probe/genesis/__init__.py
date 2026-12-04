"""Genesis 受控物理读取：共享管线。

data.py   清单/前缀/采样/模式索引/缩放/video_sha
pool.py   掩码 -> token 网格权重；target/global/delta 池化（fp32）
store.py  每 episode npz 落盘（.tmp + os.replace，幂等）、加载 (N,Lσ,D)、暂停/恢复工具
readout_bridge.py  importlib 加载原包读取器并 monkeypatch（只在 diffusion_encoder 环境用）
table.py  结果 -> 与 PKG/results 同 schema 的记录 / CSV 拼表
说明见 README_genesis_pipeline.md。本包 data/pool/store 只依赖 numpy + torch，可在各模型 env 中导入。
"""
