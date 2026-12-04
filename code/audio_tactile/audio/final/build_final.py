#!/usr/bin/env python
"""音频编码器 x RealImpact 正式结果表生成脚本。

只读：R/extracted/audio_encoder/outputs/ri_probe/*（旧结果）与 R/work/audio_encoder/outputs/ri_probe_new/*（新结果，存在时）。
写出：R/audio_encoder_results.txt、R/final/*.csv、R/final/selected_configs.csv、R/final/validation_notes.md。
口径：每个格子 (编码器, 输入版本, 麦克风子集或划分, 读出方式) 在候选 (池化, 层) 中按全部运行的验证指标均值取最大，
      平局取更浅层、再取 mean 池化；报告该配置测试指标的均值与样本标准差（ddof=1，跨全部运行）。
新旧合并：Whisper 距离除 峰值归一化/单麦克风 外的格子只用 ri_probe_new/distance_whisper_fill；材质四类的 AudioMAE/AST/
      Whisper/Qwen 只用 ri_probe_new/material_multiclass_enc；其余格子只用旧 results.csv。同一格子不混拼新旧运行。
用法：<python> -I R/final/build_final.py      （只用 CPU，依赖 numpy、pandas）
2026-10-25：txt 与各表 csv 改为无代号、无指代的中文描述（每张表说明自成一体），数字不变；selected_configs.csv 与核对文件不变。
"""
import datetime
import glob
import json
import os
import re
import unicodedata

import numpy as np
import pandas as pd

R = (os.environ.get("OUTPUT_ROOT", ".") + "/audio_release")
OLD = os.path.join(R, "extracted/audio_encoder/outputs/ri_probe")
NEW = os.environ.get("BUILD_FINAL_NEW", os.path.join(R, "work/audio_encoder/outputs/ri_probe_new"))
FIN = os.environ.get("BUILD_FINAL_OUT", os.path.join(R, "final"))
OUT_TXT = os.path.join(FIN, "audio_encoder_results.txt") if "BUILD_FINAL_OUT" in os.environ else os.path.join(R, "audio_encoder_results.txt")
CHECK_MD = os.path.join(FIN, "validation_notes.md")
ORACLE_CELLS = os.path.join(OLD, "enc_compare/tables_multi/result_cells.csv")
TOL = 1e-12

ENCS = ["beats", "audiomae", "ast", "whisper", "qwenomni", "beats_rand", "logmel", "rms"]
PRETRAINED = ["beats", "audiomae", "ast", "whisper", "qwenomni"]
BASELINES = ["beats_rand", "logmel", "rms"]
NAME = {"beats": "BEATs", "audiomae": "AudioMAE", "ast": "AST", "whisper": "Whisper-large-v3",
        "qwenomni": "Qwen2.5-Omni 音频编码器", "beats_rand": "BEATs 随机初始化", "logmel": "log-mel 频谱",
        "rms": "RMS 能量"}
FAM = {"beats": "beats", "beats_rand": "beats", "logmel": "beats", "rms": "beats",
       "audiomae": "enc", "ast": "enc", "whisper": "enc2", "qwenomni": "enc2"}
LAYERS = {"beats": [4, 8, 12], "beats_rand": [4, 8, 12], "audiomae": [4, 8, 12], "ast": [4, 8, 12],
          "whisper": [2, 4, 6, 8], "qwenomni": [2, 4, 6, 8], "logmel": [0], "rms": [0]}
POOLS = {k: (["na"] if k in ("logmel", "rms") else ["mean", "onset"]) for k in ENCS}
POOL_ORDER = {"mean": 0, "onset": 1, "na": 2}
POOL_CN = {"mean": "整段平均", "onset": "开头半秒平均", "na": ""}
VER_CN = {"raw": "原始幅值", "norm": "峰值归一化"}
SUB_CN = {"mic7": "单个麦克风", "allmic": "15 个麦克风"}
SPLIT_CN = {"lomo": "留一材质", "looobj": "留出物体"}
PROBE_CN = {"linear": "线性读出", "mlp": "神经网络读出"}
HEAD_CN = {"H0": "余弦相似度", "H1": "线性投影", "H2": "神经网络投影"}
SEEDS = [0, 1, 2]


def real_layer(enc, L):
    if enc in ("logmel", "rms"):
        return None
    return 4 * int(L) if enc in ("whisper", "qwenomni") else int(L)


def cfg_cn(enc, pool, layer):
    if enc in ("logmel", "rms") or pool is None:
        return ""
    return f"{POOL_CN[pool]} 第 {real_layer(enc, layer)} 层"


_cache = {}


def load_csv(path):
    if path not in _cache:
        if not os.path.exists(path):
            _cache[path] = None
        else:
            df = pd.read_csv(path, dtype={"pool": str, "version": str, "encoder": str})
            assert df["pool"].notna().all(), path
            _cache[path] = df
    return _cache[path]


def load_json(path):
    return json.load(open(path)) if os.path.exists(path) else None


def pick(g, val_col):
    """g: 候选表（列 pool, layer, val, ...）。验证均值最大；平局取更浅层，再取 mean 池化。"""
    best = g["val"].max()
    c = g[g["val"] >= best - TOL].copy()
    c["po"] = c["pool"].map(POOL_ORDER)
    return c.sort_values(["layer", "po"]).iloc[0]


def agg_candidates(sub, keys, test_col, val_col, extra=()):
    agg = dict(val=(val_col, "mean"), test=(test_col, "mean"), std=(test_col, "std"), n=(test_col, "size"))
    for e in extra:
        agg[e + "_mean"] = (e, "mean")
    return sub.groupby(keys).agg(**agg).reset_index()


DIST_NM7 = {"beats": "distance_l4812_norm_mic7", "enc": "distance_l4812_enc_norm_mic7", "enc2": "distance_l4812_enc2_norm_mic7"}
DIST_FULL = {"beats": "distance_l4812", "enc": "distance_l4812_enc", "enc2": "distance_l4812_enc2"}
WHISPER_FILL = os.path.join(NEW, "distance_whisper_fill")


def dist_source(enc, ver, sub):
    if enc == "whisper" and (ver, sub) != ("norm", "mic7"):
        return WHISPER_FILL, "新"
    d = DIST_NM7[FAM[enc]] if (ver, sub) == ("norm", "mic7") else DIST_FULL[FAM[enc]]
    return os.path.join(OLD, d), "旧"


def dist_rows(enc, ver, sub, probe):
    d, origin = dist_source(enc, ver, sub)
    df = load_csv(os.path.join(d, "results.csv"))
    if df is None:
        return d, origin, None
    s = df[(df.encoder == enc) & (df.version == ver) & (df.subset == sub) & (df.probe == probe)]
    return d, origin, s


def dist_cell(enc, ver, sub, probe):
    res = dict(exp="距离", enc=enc, version=ver, subset_or_split=sub, readout=probe)
    if probe == "mlp" and enc == "rms":
        res.update(status="不适用")
        return res
    d, origin, s = dist_rows(enc, ver, sub, probe)
    res.update(source_csv=os.path.join(d, "results.csv"), origin=origin)
    if s is None or len(s) == 0:
        res.update(status="待补", n_runs=0)
        return res
    if probe == "linear":
        cand = [(p, L) for p in POOLS[enc] for L in LAYERS[enc]]
    else:
        mj = load_json(os.path.join(d, "mlp_layers.json")) or {}
        cand = [(p, mj[f"{enc}|{ver}|{sub}|{p}"]) for p in POOLS[enc] if f"{enc}|{ver}|{sub}|{p}" in mj]
        if enc == "logmel":
            cand = [("na", 0)]
        if not cand:
            cand = sorted(set(map(tuple, s[["pool", "layer"]].values.tolist())))
            res["note"] = "mlp_layers.json 无此键，按已有行"
    g = agg_candidates(s, ["pool", "layer"], "acc", "val_acc", extra=("macro_f1",))
    have = {(r.pool, int(r.layer)): int(r.n) for r in g.itertuples()}
    missing = [c for c in cand if have.get((c[0], int(c[1])), 0) != len(SEEDS) * 5]
    res.update(n_runs=int(len(s)), n_runs_expected=len(cand) * 15, n_candidates=len(cand))
    if missing:
        res.update(status="待补" if origin == "新" or len(s) < len(cand) * 15 else "不完整",
                   detail=f"缺候选 {missing}")
        return res
    g = g[[(p, int(L)) in {(a, int(b)) for a, b in cand} for p, L in zip(g.pool, g.layer)]]
    b = pick(g, "val")
    res.update(status="ok", pool=b["pool"], layer=int(b["layer"]), val_mean=float(b["val"]), test_mean=float(b["test"]),
               test_std=float(b["std"]), macro_f1_mean=float(b["macro_f1_mean"]), n_runs_cell=int(b["n"]))
    o = g.sort_values("test", ascending=False).iloc[0]
    res.update(oracle_pool=o["pool"], oracle_layer=int(o["layer"]), oracle_test=float(o["test"]))
    return res


def dist_layer_pool(enc, ver, sub, layer):
    """按层拆开：固定层，按验证 acc 选池化（线性）。"""
    d, origin, s = dist_rows(enc, ver, sub, "linear")
    if s is None or len(s) == 0:
        return None
    s = s[s.layer == layer]
    g = agg_candidates(s, ["pool", "layer"], "acc", "val_acc")
    if len(g) != len(POOLS[enc]) or (g["n"] != 15).any():
        return None
    b = pick(g, "val")
    return dict(pool=b["pool"], val=float(b["val"]), test=float(b["test"]), std=float(b["std"]), n=int(b["n"]))


PERM = {"beats": ("distance_l4812_norm_mic7", "perm_test.json"),
        "audiomae": ("distance_l4812_enc_norm_mic7", "perm_test_audiomae.json"),
        "ast": ("distance_l4812_enc_norm_mic7", "perm_test.json"),
        "whisper": ("distance_l4812_enc2_norm_mic7", "perm_test_whisper.json"),
        "qwenomni": ("distance_l4812_enc2_norm_mic7", "perm_test_qwenomni.json")}


def perm_info(enc):
    if enc not in PERM:
        return None
    f = os.path.join(OLD, *PERM[enc])
    j = load_json(f)
    if j is None:
        return None
    assert j["encoder"] == enc and j["version"] == "norm" and j["subset"] == "mic7" and j["probe"] == "linear"
    return dict(file=f, pool=j["pool"], layer=int(j["layer"]), p=float(j["p_value"]), n_perm=int(j["n_perm"]),
                observed=float(j["observed_acc"]), null_mean=float(j["null_mean"]), null_q95=float(j["null_q95"]),
                seed=int(j["seed"]), selected_by=j["selected_by"], perm_mode=j.get("perm_mode"))


MAT_DIR = {"beats": "material_l4812", "enc": "material_l4812_enc", "enc2": "material_l4812_enc2"}


def mat_rows(enc, ver, split, head):
    d = os.path.join(OLD, MAT_DIR[FAM[enc]])
    df = load_csv(os.path.join(d, "results.csv"))
    s = df[(df.encoder == enc) & (df.version == ver) & (df.split == split) & (df["head"] == head)]
    return d, s


def mat_cell(enc, ver, split, head):
    res = dict(exp="材质成对", enc=enc, version=ver, subset_or_split=split, readout=head)
    if enc == "rms":
        res.update(status="不适用")
        return res
    d, s = mat_rows(enc, ver, split, head)
    res.update(source_csv=os.path.join(d, "results.csv"), origin="旧")
    nf = 4 if split == "lomo" else 5
    per = nf * (1 if head == "H0" else 3)
    if head == "H2":
        sel = load_json(os.path.join(d, "h2_layer_selection.json"))
        if enc == "logmel":
            cand = [("na", 0)]
        else:
            cand = [(p, sel[f"{enc}/{ver}/{p}/{split}"]["layer"]) for p in POOLS[enc]]
    else:
        cand = [(p, L) for p in POOLS[enc] for L in LAYERS[enc]]
    g = agg_candidates(s, ["pool", "layer"], "auroc", "val_auroc")
    have = {(r.pool, int(r.layer)): int(r.n) for r in g.itertuples()}
    missing = [c for c in cand if have.get((c[0], int(c[1])), 0) != per]
    extra = sorted(set(have) - {(a, int(b)) for a, b in cand})
    res.update(n_runs=int(len(s)), n_runs_expected=len(cand) * per, n_candidates=len(cand))
    if missing or len(s) == 0:
        res.update(status="待补" if len(s) == 0 else "不完整", detail=f"缺候选 {missing}")
        return res
    if extra:
        res["note"] = f"有候选外的行 {extra}（未使用）"
    g = g[[(p, int(L)) in {(a, int(b)) for a, b in cand} for p, L in zip(g.pool, g.layer)]]
    b = pick(g, "val")
    res.update(status="ok", pool=b["pool"], layer=int(b["layer"]), val_mean=float(b["val"]), test_mean=float(b["test"]),
               test_std=float(b["std"]), n_runs_cell=int(b["n"]))
    o = g.sort_values("test", ascending=False).iloc[0]
    res.update(oracle_pool=o["pool"], oracle_layer=int(o["layer"]), oracle_test=float(o["test"]))
    return res


def mat_layer_pool(enc, ver, split, head, layer):
    d, s = mat_rows(enc, ver, split, head)
    s = s[s.layer == layer]
    per = (4 if split == "lomo" else 5) * (1 if head == "H0" else 3)
    g = agg_candidates(s, ["pool", "layer"], "auroc", "val_auroc")
    if len(g) != len(POOLS[enc]) or (g["n"] != per).any():
        return None
    b = pick(g, "val")
    return dict(pool=b["pool"], val=float(b["val"]), test=float(b["test"]), std=float(b["std"]), n=int(b["n"]))


MC_OLD = os.path.join(OLD, "material_multiclass")
MC_NEW = os.path.join(NEW, "material_multiclass_enc")


def mc_dir(enc):
    return MC_OLD if enc in ("beats", "beats_rand", "logmel") else MC_NEW


def mc_cell(enc, ver, probe):
    res = dict(exp="材质四类", enc=enc, version=ver, subset_or_split="looobj", readout=probe)
    if enc == "rms":
        res.update(status="不适用")
        return res
    d = mc_dir(enc)
    res.update(source_csv=os.path.join(d, "results.csv"), source_summary=os.path.join(d, "summary.csv"),
               origin="旧" if d == MC_OLD else "新")
    df = load_csv(os.path.join(d, "results.csv"))
    sm = load_csv(os.path.join(d, "summary.csv"))
    if df is None or sm is None:
        res.update(status="待补", n_runs=0)
        return res
    s = df[(df.encoder == enc) & (df.version == ver) & (df.probe == probe)]
    per = 5 * (1 if probe == "linear" else 3)
    cand = [(p, L) for p in POOLS[enc] for L in LAYERS[enc]]
    g = agg_candidates(s, ["pool", "layer"], "acc", "val_acc")
    have = {(r.pool, int(r.layer)): int(r.n) for r in g.itertuples()}
    missing = [c for c in cand if have.get(c, 0) != per]
    res.update(n_runs=int(len(s)), n_runs_expected=len(cand) * per, n_candidates=len(cand))
    if missing or len(s) == 0:
        res.update(status="待补" if len(s) == 0 else "不完整", detail=f"缺候选 {missing}")
        return res
    g = g[[(p, int(L)) in set(cand) for p, L in zip(g.pool, g.layer)]]
    b = pick(g, "val")
    row = sm[(sm.encoder == enc) & (sm.version == ver) & (sm.pool == b["pool"]) & (sm.layer == int(b["layer"]))
             & (sm.probe == probe)]
    assert len(row) == 1, (enc, ver, probe, len(row))
    row = row.iloc[0]
    assert abs(row["val_acc_mean"] - b["val"]) < 1e-6, (enc, ver, probe)
    res.update(status="ok", pool=b["pool"], layer=int(b["layer"]), val_mean=float(b["val"]),
               test_mean=float(row["seg_acc"]), test_std=float(row["seg_acc_std_seeds"]),
               macro_f1=float(row["macro_f1"]), macro_f1_std=float(row["macro_f1_std_seeds"]),
               obj_acc=float(row["obj_acc"]), obj_acc_std=float(row["obj_acc_std_seeds"]),
               n_seeds=int(row["n_seeds"]), foldmean_acc=float(b["test"]), foldmean_acc_std=float(b["std"]),
               n_runs_cell=int(b["n"]), **{f"recall_{m}": float(row[f"recall_{m}"]) for m in ("Ceramic", "Metal", "Plastic", "Glass")})
    return res


def mc_majority():
    sm = load_csv(os.path.join(MC_OLD, "summary.csv"))
    r = sm[sm.encoder == "majority"].iloc[0]
    return dict(seg_acc=float(r["seg_acc"]), macro_f1=float(r["macro_f1"]), obj_acc=float(r["obj_acc"]))


def w(s):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(s))


def ljust(s, n):
    return str(s) + " " * max(0, n - w(s))


def rjust(s, n):
    return " " * max(0, n - w(s)) + str(s)


def render(groups, header, rows, left_cols=1, gap=2, aligns=None):
    """groups: [(文字, 跨列数)]（可为 None）；header: 列名；rows: 行（list）或 None 表示点线分隔。"""
    ncol = len(header)
    widths = [w(h) for h in header]
    for r in rows:
        if r is None:
            continue
        for i, c in enumerate(r):
            widths[i] = max(widths[i], w(c))
    if groups:
        i = 0
        for text, span in groups:
            tot = sum(widths[i:i + span]) + gap * (span - 1)
            if w(text) > tot:
                extra = w(text) - tot
                for k in range(span):
                    widths[i + k] += extra // span + (1 if k >= span - extra % span else 0)
            i += span
    total = sum(widths) + gap * (ncol - 1)
    out = ["-" * total]

    def line(cells):
        parts = []
        for i, c in enumerate(cells):
            left = (aligns[i] == "l") if aligns else (i < left_cols)
            parts.append(ljust(c, widths[i]) if left else rjust(c, widths[i]))
        return (" " * gap).join(parts).rstrip()

    if groups:
        parts, i = [], 0
        for text, span in groups:
            tot = sum(widths[i:i + span]) + gap * (span - 1)
            parts.append(ljust(text, tot) if i < left_cols else rjust(text, tot))
            i += span
        out.append((" " * gap).join(parts).rstrip())
    out.append(line(header))
    out.append("-" * total)
    for r in rows:
        out.append("·" * total if r is None else line(r))
    out.append("-" * total)
    return "\n".join(out)


def f3(x):
    return f"{x:.3f}"


def cell_ms(c, std=True):
    if c["status"] == "ok":
        return f"{c['test_mean']:.3f} ± {c['test_std']:.3f}" if std else f3(c["test_mean"])
    if c["status"] == "不适用":
        return "—"
    return "待补" if c["status"] == "待补" else "不完整"


def cell_cfg(c):
    return cfg_cn(c["enc"], c.get("pool"), c.get("layer")) if c["status"] == "ok" else ""


DISP = {"beats": "BEATs", "audiomae": "AudioMAE", "ast": "AST", "whisper": "Whisper-large-v3",
        "qwenomni": "Qwen2.5-Omni 音频编码器", "beats_rand": "BEATs 未训练（随机权重）", "logmel": "频谱统计量",
        "rms": "整段音量（单个数字）"}
SPLIT_LONG = {"lomo": "测试材质训练时没见过", "looobj": "测试物体没见过、材质见过"}
EXP_DIST = {"mic7": "四档距离分类，单个麦克风", "allmic": "四档距离分类，15 个麦克风"}
EXP_MAT = {s: "材质成对判断，" + SPLIT_LONG[s] for s in SPLIT_LONG}
STATUS_CN = {"ok": "已完成", "待补": "待补", "不完整": "不完整"}
WRAP = 134
_NO_BREAK_BEFORE = set("，。；：、）》”’！？")
_NO_BREAK_AFTER = set("（《“‘")


def wrap(text, first, indent, width=WRAP):
    """按显示宽度折行：英文数字串不拆开，中文标点不放行首。"""
    text = re.sub(r"(?<=[）\u4e00-\u9fff]) (?=[\u4e00-\u9fff])", "", text)
    toks = []
    for t in re.findall(r"[\x21-\x7e]+| |.", text):
        if toks and (t in _NO_BREAK_BEFORE or toks[-1][-1] in _NO_BREAK_AFTER) and t != " ":
            toks[-1] += t
        else:
            toks.append(t)
    lines, cur = [], first
    for t in toks:
        if w(cur + t) > width and cur.strip() and cur != first:
            lines.append(cur.rstrip())
            cur = indent
            if t == " ":
                continue
        cur += t
    lines.append(cur.rstrip())
    return lines


def desc(items):
    """说明块：每个条目一段，标签后接冒号。"""
    out = ["说明："]
    for label, text in items:
        out += wrap(text, f"  {label}：", "    ")
    return out


T_DATA = ("RealImpact 公开数据集，真实物体被敲击时的录音。每个物体在 4 个水平距离 × 10 个角度 × 15 个麦克风下各录一段，"
          "共 600 段；15 个麦克风等间距装在一根竖杆上，高度各不相同。每段录音取敲击后的前 2 秒。")
T_DATA_DIST = {"mic7": "四档距离分类用 34 个物体，只用竖杆正中间高度的一个麦克风，每个物体 40 段（4 个距离 × 10 个角度）。",
               "allmic": "四档距离分类用 34 个物体，用全部 15 个麦克风的录音，每个物体 600 段。"}
T_DATA_MAT = "材质实验用材质已知的 28 个物体：陶瓷 14 个、金属 8 个、塑料 4 个、玻璃 2 个；每个物体的 600 段录音全部使用。"
T_INPUT = ("原始幅值 = 保留录音原来的音量（所有片段乘同一个常数）；峰值归一化 = 把每段录音的最大振幅调到同一个值，"
           "去掉音量大小的线索，用来检验成绩是否只靠音量。")
T_POOL = ("神经网络某一层的输出是按时间排列的一串特征，用两种池化方式变成一个向量：整段平均 = 对 2 秒内全部时间位置取平均；"
          "开头半秒平均 = 只对敲击开始后约 0.5 秒取平均。")
T_TASK_DIST = "从一段录音判断麦克风离物体的水平距离属于四档中的哪一档，四档约为 0.23、0.56、0.90、1.23 米。"
T_TASK_MAT = "给两段来自不同物体的录音，判断两个物体是不是同一种材质。"
T_TASK_MC = "从一段录音直接判断物体是陶瓷、金属、塑料还是玻璃。"
T_SPLIT_DIST = ("34 个物体分成 5 份，轮流拿 1 份做测试、剩下 4 份训练读出器，测试物体在训练时从没出现过。每份测试重复训练 3 次，"
                "每次重新抽验证物体、重新初始化读出器，共 15 次。")
T_SPLIT_MAT = {
    "lomo": ("整种材质留出：把一种材质的全部物体留出来做测试，读出器训练时完全没见过被留出的材质；陶瓷、金属、塑料、玻璃轮流留出，"
             "共 4 份。测试用的录音对总是来自两个不同物体：留出材质的两个物体组成的对算同材质，留出材质的物体与另外三种材质的物体"
             "组成的对算不同材质，两类对的数量相同。每份测试重新初始化读出器重复训练 3 次，共 12 次；余弦相似度不训练，每份只算 1 次，"
             "共 4 次。"),
    "looobj": ("留出物体：28 个物体按材质分层分成 5 份，轮流拿 1 份做测试、剩下 4 份训练；测试物体训练时没见过，但测试物体的材质"
               "在训练物体中出现过。测试用的录音对总是来自两个不同的测试物体，同材质对和不同材质对的数量相同。每份测试重新初始化读出器"
               "重复训练 3 次，共 15 次；余弦相似度不训练，每份只算 1 次，共 5 次。")}
T_SPLIT_MC = ("留出物体：28 个物体按材质分层分成 5 份，轮流拿 1 份做测试、剩下 4 份训练读出器；测试物体训练时没见过，但测试物体的"
              "材质在训练物体中出现过。5 份测试合起来覆盖全部 28 个物体的 16800 段录音。")
T_VAL = "验证物体是从训练物体中按材质分层抽出的约四分之一，与测试物体不重合。"
T_READ_DIST = ("线性读出 = 逻辑回归（一种线性分类器），惩罚强度按验证物体上的成绩选；神经网络读出 = 含一个 256 维隐藏层的"
               "小型多层感知机，按验证物体上的成绩提前停止训练。")
T_READ_MAT = ("三种比较方式：余弦相似度 = 直接比较两段录音特征向量的方向，不训练；线性投影 = 先在训练物体的录音对上学一个线性投影，"
              "再比较投影后的余弦相似度；神经网络投影 = 用两层的小网络投影后再比较余弦相似度。")
T_MLP_LAYER_DIST = "神经网络读出只在线性读出按验证物体选出的层上训练（两种池化各一个层），再按验证物体上的成绩选池化。"
T_MLP_LAYER_MAT = "神经网络投影只在线性投影按验证物体选出的层上训练（两种池化各一个层），再按验证物体上的成绩选池化。"
T_ACC_DIST = "正确率 = 测试录音中判对的片段所占比例；四档距离随机猜的正确率为 0.25。"
T_AUC = ("同异材质区分度 = 随机抽一对同材质的录音和一对不同材质的录音，同材质那一对的相似度更高的概率；随机猜为 0.5，"
         "同材质与不同材质完全分开为 1。")
T_PM = "表中写成“平均值 ± 标准差”，平均值是全部 {n}测试成绩的平均，± 后面是标准差，表示不同测试物体之间成绩的波动。"
T_SEL_ROW = "每个模型下面一行是按验证物体选中的池化和层。"


def t_layers(encs):
    a = [DISP[e] for e in ("beats", "audiomae", "ast", "beats_rand") if e in encs]
    b = [DISP[e] for e in ("whisper", "qwenomni") if e in encs]
    s = "候选层：" + "、".join(a) + " 测第 4、8、12 层；" + " 和 ".join(b) + " 测第 8、16、24、32 层。"
    nn = [DISP[e] for e in ("logmel", "rms") if e in encs]
    if nn:
        s += "和".join(nn) + " 不是神经网络，没有层和池化。"
    return s


def t_select(score):
    return (f"在候选的池化和层中，取验证物体上平均{score}最高的一组（{score}一样时取更浅的层，再取整段平均），"
            "表中报告被选中的一组在测试物体上的成绩；测试物体不参与任何选择。" + T_VAL)


def t_base(encs):
    d = {"beats_rand": f"{DISP['beats_rand']} = 网络结构与 BEATs 完全相同，权重随机、没有经过训练，用来看网络结构本身能读出多少",
         "logmel": f"{DISP['logmel']} = 不用神经网络，把录音按频率分成 64 个频带，取每个频带的对数能量在时间上的平均值和标准差，"
                   "共 128 个数",
         "rms": f"{DISP['rms']} = 每段录音只算一个数，即整段波形的均方根能量（分贝）；在原始幅值输入下，音量这个数字能反映"
                "“离得近声音大”，峰值归一化后音量线索被去掉"}
    return "；".join(d[e] for e in ("beats_rand", "logmel", "rms") if e in encs) + "。"


T_PRETRAINED = "5 个预训练模型 = BEATs、AudioMAE、AST、Whisper-large-v3、Qwen2.5-Omni 音频编码器。"


def main():
    os.makedirs(FIN, exist_ok=True)
    now = datetime.datetime.now()
    cells = []

    D = {}
    for enc in ENCS:
        for sub in ("mic7", "allmic"):
            for ver in ("raw", "norm"):
                for probe in ("linear", "mlp"):
                    c = dist_cell(enc, ver, sub, probe)
                    D[(enc, sub, ver, probe)] = c
                    cells.append(c)
    P = {enc: perm_info(enc) for enc in PRETRAINED}

    M = {}
    for enc in ENCS:
        if enc == "rms":
            continue
        for split in ("lomo", "looobj"):
            for ver in ("raw", "norm"):
                for head in ("H0", "H1", "H2"):
                    c = mat_cell(enc, ver, split, head)
                    M[(enc, split, ver, head)] = c
                    cells.append(c)
    C = {}
    for enc in ENCS:
        if enc == "rms":
            continue
        for ver in ("raw", "norm"):
            for probe in ("linear", "mlp"):
                c = mc_cell(enc, ver, probe)
                C[(enc, ver, probe)] = c
                cells.append(c)
    maj = mc_majority()

    sel_rows = []
    for c in cells:
        if c["status"] == "不适用":
            continue
        r = dict(experiment=c["exp"], encoder=c["enc"], encoder_name=NAME[c["enc"]], version=c["version"],
                 subset_or_split=c["subset_or_split"], readout=c["readout"], status=c["status"],
                 pool=c.get("pool"), layer_stored=c.get("layer"),
                 layer_real=real_layer(c["enc"], c["layer"]) if c.get("layer") is not None else None,
                 val_metric=("val_acc" if c["exp"] != "材质成对" else "val_auroc"), val_mean=c.get("val_mean"),
                 test_metric={"距离": "acc", "材质成对": "auroc", "材质四类": "seg_acc(pooled oof)"}[c["exp"]],
                 test_mean=c.get("test_mean"), test_std=c.get("test_std"),
                 n_runs_cell=c.get("n_runs_cell"), n_runs_all_candidates=c.get("n_runs"),
                 n_runs_expected=c.get("n_runs_expected"), origin=c.get("origin"), source_csv=c.get("source_csv"),
                 source_summary=c.get("source_summary"), detail=c.get("detail", c.get("note")))
        sel_rows.append(r)
    sel = pd.DataFrame(sel_rows)
    for col in ("layer_stored", "layer_real", "n_runs_cell", "n_runs_all_candidates", "n_runs_expected"):
        sel[col] = sel[col].astype("Int64")
    sel.to_csv(os.path.join(FIN, "selected_configs.csv"), index=False)

    def lay(enc, c):
        return real_layer(enc, c["layer"]) if c.get("layer") is not None else None

    def pool_cn(c):
        return POOL_CN.get(c.get("pool"), "") if c.get("pool") else ""

    def dist_df():
        rows = []
        for (enc, sub, ver, probe), c in D.items():
            if c["status"] == "不适用":
                continue
            rows.append({"模型": DISP[enc], "用到的麦克风": SUB_CN[sub], "输入": VER_CN[ver], "读出器": PROBE_CN[probe],
                         "完成情况": STATUS_CN[c["status"]], "选中的池化": pool_cn(c), "选中的层": lay(enc, c),
                         "验证物体上的平均正确率": c.get("val_mean"), "测试正确率平均值": c.get("test_mean"),
                         "测试正确率标准差": c.get("test_std"), "测试四档平均综合分": c.get("macro_f1_mean"),
                         "训练测试次数": c.get("n_runs_cell")})
        df = pd.DataFrame(rows)
        df["选中的层"] = df["选中的层"].astype("Int64")
        return df

    dist_df().to_csv(os.path.join(FIN, "distance_classification.csv"), index=False)
    prow = []
    for enc in PRETRAINED:
        p = P[enc]
        c = D[(enc, "mic7", "norm", "linear")]
        if p:
            prow.append({"模型": DISP[enc], "检验用的池化": POOL_CN[p["pool"]], "检验用的层": real_layer(enc, p["layer"]),
                         "与按验证物体选中的池化和层相同": "是" if (c["status"] == "ok" and p["pool"] == c["pool"]
                                                         and p["layer"] == c["layer"]) else "否",
                         "打乱次数": p["n_perm"], "用真实标签的正确率": p["observed"], "打乱后的平均正确率": p["null_mean"],
                         "打乱后正确率的第95百分位数": p["null_q95"], "打乱标签检验p值": p["p"]})
    pd.DataFrame(prow).to_csv(os.path.join(FIN, "shuffled_label_test.csv"), index=False)
    mrows = []
    for (enc, split, ver, head), c in M.items():
        mrows.append({"模型": DISP[enc], "测试方式": SPLIT_LONG[split], "输入": VER_CN[ver], "比较方式": HEAD_CN[head],
                      "完成情况": STATUS_CN[c["status"]], "选中的池化": pool_cn(c), "选中的层": lay(enc, c),
                      "验证物体上的同异材质区分度": c.get("val_mean"), "测试同异材质区分度平均值": c.get("test_mean"),
                      "测试同异材质区分度标准差": c.get("test_std"), "训练测试次数": c.get("n_runs_cell")})
    mdf = pd.DataFrame(mrows)
    mdf["选中的层"] = mdf["选中的层"].astype("Int64")
    mdf.to_csv(os.path.join(FIN, "material_pair_classification.csv"), index=False)
    crow = []
    for (enc, ver, probe), c in C.items():
        crow.append({"模型": DISP[enc], "输入": VER_CN[ver], "读出器": PROBE_CN[probe], "完成情况": STATUS_CN[c["status"]],
                     "选中的池化": pool_cn(c), "选中的层": lay(enc, c),
                     "验证物体上的平均正确率": c.get("val_mean"), "逐段正确率": c.get("test_mean"),
                     "逐段正确率标准差": c.get("test_std"), "四类平均综合分": c.get("macro_f1"),
                     "四类平均综合分标准差": c.get("macro_f1_std"), "逐物体正确率": c.get("obj_acc"),
                     "逐物体正确率标准差": c.get("obj_acc_std"), "重复训练次数": c.get("n_seeds"),
                     "陶瓷片段判对比例": c.get("recall_Ceramic"), "金属片段判对比例": c.get("recall_Metal"),
                     "塑料片段判对比例": c.get("recall_Plastic"), "玻璃片段判对比例": c.get("recall_Glass"),
                     "逐份测试正确率平均值": c.get("foldmean_acc"), "逐份测试正确率标准差": c.get("foldmean_acc_std")})
    crow.append({"模型": "全部猜陶瓷", "输入": "", "读出器": "", "完成情况": STATUS_CN["ok"], "逐段正确率": maj["seg_acc"],
                 "四类平均综合分": maj["macro_f1"], "逐物体正确率": maj["obj_acc"]})
    cdf = pd.DataFrame(crow)
    cdf["选中的层"] = cdf["选中的层"].astype("Int64")
    cdf.to_csv(os.path.join(FIN, "material_classification.csv"), index=False)

    lrows = []
    LAY = {}
    for enc in PRETRAINED + ["beats_rand"]:
        for L in LAYERS[enc]:
            for key, fn in ((("dist", "mic7", "raw"), lambda: dist_layer_pool(enc, "raw", "mic7", L)),
                            (("dist", "mic7", "norm"), lambda: dist_layer_pool(enc, "norm", "mic7", L)),
                            (("mat", "lomo", "raw"), lambda: mat_layer_pool(enc, "raw", "lomo", "H1", L)),
                            (("mat", "lomo", "norm"), lambda: mat_layer_pool(enc, "norm", "lomo", "H1", L)),
                            (("mat", "looobj", "raw"), lambda: mat_layer_pool(enc, "raw", "looobj", "H1", L)),
                            (("mat", "looobj", "norm"), lambda: mat_layer_pool(enc, "norm", "looobj", "H1", L))):
                r = fn()
                LAY[(enc, L) + key] = r
                dist = key[0] == "dist"
                lrows.append({"模型": DISP[enc], "层": real_layer(enc, L),
                              "实验": EXP_DIST["mic7"] + "，线性读出" if dist else EXP_MAT[key[1]] + "，线性投影",
                              "成绩指标": "正确率" if dist else "同异材质区分度",
                              "输入": VER_CN[key[2]], "完成情况": STATUS_CN["ok"] if r else "待补",
                              "按验证物体选的池化": POOL_CN[r["pool"]] if r else "", "验证物体上的成绩": r["val"] if r else None,
                              "测试成绩平均值": r["test"] if r else None, "测试成绩标准差": r["std"] if r else None,
                              "训练测试次数": r["n"] if r else None})
    pd.DataFrame(lrows).to_csv(os.path.join(FIN, "layerwise_readouts.csv"), index=False)

    pending_any = any(c["status"] in ("待补", "不完整") for c in cells)
    T = []
    A = T.append

    def AL(lines):
        T.extend(lines)

    bar = "=" * 100
    A(bar)
    A(f"音频编码器能听出多少物理信息：结果总表（{now:%Y-%m-%d}）")
    A(bar)
    intro = [
        ("问题", "不微调的音频编码器，内部特征里能否直接读出敲击录音中的物理信息——麦克风离物体多远、物体是什么材质？做法是把录音"
                 "片段送进编码器，取某一层的特征，再训练一个很简单的读出器去预测目标；读出器越简单、成绩越好，说明物理信息越直接地"
                 "存在于特征中。表中都是测试物体上的成绩，测试物体在训练读出器时从没出现过。"),
        ("数据", T_DATA + "四档距离分类用 34 个物体；材质实验用材质已知的 28 个物体（陶瓷 14 个、金属 8 个、塑料 4 个、玻璃 2 个）。"),
        ("模型", "5 个预训练音频编码器：BEATs、AudioMAE、AST、Whisper-large-v3、Qwen2.5-Omni 音频编码器；3 个对照基线："
                 f"{DISP['beats_rand']}、{DISP['logmel']}、{DISP['rms']}。"),
        ("实验", f"{EXP_DIST['mic7']}；{EXP_DIST['allmic']}；{EXP_MAT['lomo']}；{EXP_MAT['looobj']}；原始幅值与峰值归一化对照；"
                 "基线对照；材质四类分类；按层拆开。每张表的说明里都完整写出表格自身用到的实验设置，可以单独阅读。"),
        ("中文名与英文通称", "同异材质区分度（英文通称 AUROC）= 随机抽一对同材质的录音和一对不同材质的录音，同材质那一对的"
                           "相似度更高的概率，随机猜为 0.5，完全分开为 1。四类平均综合分（英文通称 macro-F1）= 对每种材质分别算一个"
                           "综合分，再对 4 种材质取平均；综合分同时兼顾“判得准”和“找得全”，以陶瓷为例，判得准 = 判为陶瓷的片段中"
                           "真是陶瓷的比例，找得全 = 真是陶瓷的片段中被判为陶瓷的比例，综合分取两个比例的调和平均。"
                           f"{DISP['rms']} = 整段波形的均方根能量（英文 RMS）。{DISP['logmel']} = 对数梅尔频谱（英文 log-mel）"
                           "在时间上的平均值和标准差。"),
        ("数字", "保留 3 位小数。" + ("“待补”表示还没有跑完，跑完后补上。" if pending_any else "")),
    ]
    AL([l for it in intro for l in wrap(it[1], f"{it[0]}：", "  ")])
    A("")

    A("表1  模型一览")
    AL(desc([
        ("总层数", "只数网络中逐层处理特征的计算层（英文称 Transformer 层）；特征维度是每层输出向量的长度。"
                   "Whisper-large-v3 和 Qwen2.5-Omni 两个模型只用模型里的音频编码器部分。"),
        ("AudioSet", "谷歌发布的公开音频数据集，约 200 万段 10 秒长的网络视频声音，标注了 527 类声音事件。"),
        ("训练方式", "自监督 = 不用人工标签，靠录音本身构造练习题来学；有监督 = 用人工标签来学。"),
        ("“—”", "频谱统计量和整段音量（单个数字）不是神经网络，没有层。"),
    ]))
    t1 = [
        ["BEATs", "微软", "自监督：在 AudioSet 上遮住部分频谱块，预测被遮部分的离散声音编号；未做分类微调", "12", "第 4、8、12 层", "768"],
        ["AudioMAE", "Meta", "自监督：在 AudioSet 上遮住大部分频谱块，把被遮部分重建出来", "12", "第 4、8、12 层", "768"],
        ["AST", "麻省理工学院", "有监督：在 AudioSet 上学习把录音分到 527 类声音事件", "12", "第 4、8、12 层", "768"],
        ["Whisper-large-v3", "OpenAI", "有监督：用大量带字幕的网络语音（字幕未经人工校对）学习语音转文字和翻译", "32", "第 8、16、24、32 层", "1280"],
        ["Qwen2.5-Omni 音频编码器", "阿里巴巴通义千问", "以 Whisper-large-v3 的编码器为起点，在能听、能看、能说的多模态大模型中继续训练",
         "32", "第 8、16、24、32 层", "1280"],
        None,
        [DISP["beats_rand"], "对照基线", "网络结构与 BEATs 完全相同，权重随机，没有经过训练", "12", "第 4、8、12 层", "768"],
        [DISP["logmel"], "对照基线", "不用神经网络：64 个频带的对数能量，取时间上的平均值和标准差", "—", "—", "128"],
        [DISP["rms"], "对照基线", "不用神经网络：每段一个数，即整段波形的均方根能量（分贝）", "—", "—", "1"],
    ]
    A(render(None, ["模型", "来源", "训练方式", "总层数", "测试的层", "特征维度"], t1, aligns="lllrlr"))
    A("")

    for tno, sub in (("表2", "mic7"), ("表3", "allmic")):
        A(f"{tno}  {EXP_DIST[sub]}")
        items = [("任务", T_TASK_DIST), ("数据", T_DATA + T_DATA_DIST[sub]), ("划分与测试", T_SPLIT_DIST),
                 ("两种输入", T_INPUT), ("读出器", T_READ_DIST + T_MLP_LAYER_DIST), ("池化", T_POOL),
                 ("候选层", t_layers(ENCS)[4:]), ("选池化和层", t_select("正确率")), ("基线", t_base(BASELINES)),
                 ("指标", T_ACC_DIST), ("数字", T_PM.format(n="15 次") + T_SEL_ROW)]
        dash = f"按设计不做。{DISP['rms']}只有一个数，只做线性读出，不做神经网络读出"
        if sub == "mic7":
            items.append(("打乱标签检验", "在每个物体内部把距离标签随机打乱 1000 次，每次重新训练线性读出器，统计打乱后的正确率有几次"
                                       "达到用真实标签时的正确率。p 值是“纯靠碰巧得到这么高成绩”的概率估计，越小越说明成绩不是碰巧得到的；"
                                       "打乱 1000 次时 p 值最小只能到 0.001。检验只对 5 个预训练模型的峰值归一化输入、线性读出做，"
                                       "只用第一次重复训练的 5 份测试。"))
            dash += "；打乱标签检验只对 5 个预训练模型做，基线不做"
        items.append(("“—”", dash + "。"))
        AL(desc(items))
        groups = [("", 1), (VER_CN["raw"], 2), (VER_CN["norm"], 2)] + ([("", 1)] if sub == "mic7" else [])
        header = ["模型", "线性读出", "神经网络读出", "线性读出", "神经网络读出"] + (["打乱标签检验 p 值"] if sub == "mic7" else [])
        rows = []
        for enc in ENCS:
            if enc == "rms":
                rows.append(None)
            cs = [D[(enc, sub, v, p)] for v in ("raw", "norm") for p in ("linear", "mlp")]
            r1 = [DISP[enc]] + [cell_ms(c) for c in cs]
            r2 = ["  选中的池化和层"] + [cell_cfg(c) for c in cs]
            if sub == "mic7":
                p = P.get(enc)
                r1.append(f"{p['p']:.3f}" if p else "—")
                r2.append("")
            rows.append(r1)
            if enc not in ("logmel", "rms"):
                rows.append(r2)
            if enc == "qwenomni":
                rows.append(None)
        rows = [r for i, r in enumerate(rows) if not (r is None and i > 0 and rows[i - 1] is None)]
        A(render(groups, header, rows))
        if sub == "mic7":
            diff = []
            for enc in PRETRAINED:
                p, c = P.get(enc), D[(enc, "mic7", "norm", "linear")]
                if p and c["status"] == "ok" and (p["pool"], p["layer"]) != (c["pool"], c["layer"]):
                    diff.append(f"{DISP[enc]} 检验的是{cfg_cn(enc, p['pool'], p['layer'])}")
            AL(wrap("打乱标签检验用的池化和层" + (
                "，与峰值归一化输入、线性读出按验证物体选中的池化和层相同。" if not diff else
                "与峰值归一化输入、线性读出按验证物体选中的池化和层不同的有：" + "；".join(diff) + "。"), "注：", "  "))
            ps = [P[e] for e in PRETRAINED if P.get(e)]
            if ps and all(abs(q["p"] - 1 / (1 + q["n_perm"])) < 1e-9 for q in ps):
                lo, hi = min(q["null_mean"] for q in ps), max(q["null_mean"] for q in ps)
                A(f"  {len(ps)} 个预训练模型的打乱标签检验中，打乱标签后的平均正确率"
                  + (f"都约为 {lo:.3f}，" if f"{lo:.3f}" == f"{hi:.3f}" else f"在 {lo:.3f} 到 {hi:.3f} 之间，")
                  + f"{ps[0]['n_perm']} 次打乱没有一次达到用真实标签时的正确率。")
        gaps = [DISP[e] for e in ENCS if any(D[(e, sub, v, p)]["status"] == "待补" for v in ("raw", "norm") for p in ("linear", "mlp"))]
        if gaps:
            A("待补：" + "、".join(gaps) + " 的部分条件还没有跑完。")
        A("")

    mat_encs = [e for e in ENCS if e != "rms"]
    for tno, split in (("表4", "lomo"), ("表5", "looobj")):
        A(f"{tno}  {EXP_MAT[split]}")
        AL(desc([("任务", T_TASK_MAT), ("数据", T_DATA + T_DATA_MAT), ("划分与测试", T_SPLIT_MAT[split]),
                 ("两种输入", T_INPUT), ("比较方式", T_READ_MAT[len("三种比较方式："):] + T_MLP_LAYER_MAT),
                 ("池化", T_POOL), ("候选层", t_layers(mat_encs)[4:]), ("选池化和层", t_select("同异材质区分度")),
                 ("基线", t_base(["beats_rand", "logmel"])), ("指标", T_AUC),
                 ("数字", T_PM.format(n="12 次（余弦相似度为 4 次）" if split == "lomo" else "15 次（余弦相似度为 5 次）")
                  + T_SEL_ROW + f"{DISP['logmel']}没有层和池化，不列选中的池化和层。")]))
        groups = [("", 1), (VER_CN["raw"], 3), (VER_CN["norm"], 3)]
        header = ["模型"] + [HEAD_CN[h] for h in ("H0", "H1", "H2")] * 2
        rows = []
        for enc in mat_encs:
            if enc == "beats_rand":
                rows.append(None)
            cs = [M[(enc, split, v, h)] for v in ("raw", "norm") for h in ("H0", "H1", "H2")]
            rows.append([DISP[enc]] + [cell_ms(c) for c in cs])
            if enc != "logmel":
                rows.append(["  选中的池化和层"] + [cell_cfg(c) for c in cs])
        A(render(groups, header, rows))
        A("")

    A("表6  原始幅值与峰值归一化对照")
    AL(desc([
        ("内容", "同一个实验、同一种读出方式下，两种输入的成绩并排；相差 = 峰值归一化的成绩减原始幅值的成绩，正数表示去掉音量线索后"
                 "成绩反而更好。只写平均值。"),
        ("两种输入", T_INPUT),
        ("数据", T_DATA),
        (EXP_DIST["mic7"], T_TASK_DIST + "34 个物体，只用竖杆正中间高度的一个麦克风，每个物体 40 段。" + T_SPLIT_DIST
         + "成绩为线性读出（逻辑回归）的正确率，即判对的片段所占比例，随机猜为 0.25。"),
        (EXP_DIST["allmic"], "任务、划分和读出与单个麦克风时相同，区别是用全部 15 个麦克风的录音，每个物体 600 段。"),
        (EXP_MAT["lomo"], T_TASK_MAT + T_DATA_MAT + T_SPLIT_MAT["lomo"]),
        (EXP_MAT["looobj"], f"任务和数据与“{EXP_MAT['lomo']}”相同；划分与测试：" + T_SPLIT_MAT["looobj"][len("留出物体："):]),
        ("材质成绩", "两种材质成对判断都用线性投影（先学一个线性投影，再比较投影后的余弦相似度）的同异材质区分度："
                     + T_AUC[len("同异材质区分度 = "):]),
        ("池化", T_POOL), ("候选层", t_layers(ENCS)[4:]), ("选池化和层", t_select("成绩") + "两种输入各自独立选池化和层。"),
        ("基线", t_base(BASELINES)),
        ("“—”", f"按设计不做。{DISP['rms']}只有一个数，不做材质实验。"),
    ]))
    conds6 = [("dist", "mic7", EXP_DIST["mic7"]), ("dist", "allmic", EXP_DIST["allmic"]),
              ("mat", "lomo", EXP_MAT["lomo"]), ("mat", "looobj", EXP_MAT["looobj"])]
    groups = [("", 1)] + [(c[2], 3) for c in conds6]
    header = ["模型"] + ["原始幅值", "峰值归一化", "相差"] * len(conds6)
    rows = []
    for enc in ENCS:
        if enc == "beats_rand":
            rows.append(None)
        r = [DISP[enc]]
        for kind, key, _ in conds6:
            if kind == "dist":
                a, b = D[(enc, key, "raw", "linear")], D[(enc, key, "norm", "linear")]
            else:
                if enc == "rms":
                    r += ["—", "—", "—"]
                    continue
                a, b = M[(enc, key, "raw", "H1")], M[(enc, key, "norm", "H1")]
            r += [cell_ms(a, False), cell_ms(b, False),
                  f"{b['test_mean'] - a['test_mean']:+.3f}" if a["status"] == b["status"] == "ok" else "待补"]
        rows.append(r)
    A(render(groups, header, rows))
    A("")

    A("表7  基线对照")
    AL(desc([
        ("目的", "用三个对照基线判断预训练模型学到的东西是否超出了简单的声学量。" + t_base(BASELINES)),
        ("比较对象", T_PRETRAINED + "“预训练模型中的最高成绩”取 5 个预训练模型在同一实验、同一输入下的最高成绩，"
                     "并写出取得最高成绩的模型。"),
        ("数据", T_DATA + "四档距离分类用 34 个物体；材质实验用材质已知的 28 个物体（陶瓷 14 个、金属 8 个、塑料 4 个、玻璃 2 个）。"),
        ("两种输入", T_INPUT),
        ("四档距离分类", T_TASK_DIST + "单个麦克风 = 只用竖杆正中间高度的麦克风，每个物体 40 段；15 个麦克风 = 每个物体 600 段。"
                         + T_SPLIT_DIST + "成绩为线性读出（逻辑回归）的正确率，即判对的片段所占比例，随机猜为 0.25。"),
        ("材质成对判断", T_TASK_MAT + "测试材质训练时没见过 = " + T_SPLIT_MAT["lomo"][len("整种材质留出："):]
         + "测试物体没见过、材质见过 = " + T_SPLIT_MAT["looobj"][len("留出物体："):]
         + "成绩为线性投影（先学一个线性投影，再比较投影后的余弦相似度）的同异材质区分度：" + T_AUC[len("同异材质区分度 = "):]),
        ("材质四类分类", T_TASK_MC + T_SPLIT_MC + f"成绩为线性读出的逐段正确率，即 16800 段中判对的比例；全部猜陶瓷为 {maj['seg_acc']:.3f}。"),
        ("池化", T_POOL), ("候选层", t_layers(ENCS)[4:]), ("选池化和层", t_select("成绩")),
        ("随机猜或全猜陶瓷", "不看录音时能得到的成绩：四档距离分类随机猜为 0.250，材质成对判断随机猜为 0.500，"
                             f"材质四类分类每段都判为陶瓷（陶瓷物体最多）时逐段正确率为 {maj['seg_acc']:.3f}。"),
        ("数字", "只写平均值。"),
        ("“—”", f"按设计不做。{DISP['rms']}只有一个数，不做材质实验。"),
    ]))
    conds7 = [(EXP_DIST["mic7"], lambda e, v: D[(e, "mic7", v, "linear")], "0.250"),
              (EXP_DIST["allmic"], lambda e, v: D[(e, "allmic", v, "linear")], "0.250"),
              (EXP_MAT["lomo"], lambda e, v: M.get((e, "lomo", v, "H1")), "0.500"),
              (EXP_MAT["looobj"], lambda e, v: M.get((e, "looobj", v, "H1")), "0.500"),
              ("材质四类分类", lambda e, v: C.get((e, v, "linear")), f3(maj["seg_acc"]))]
    header = ["实验与输入"] + [DISP[e] for e in BASELINES] + ["预训练模型中的最高成绩", "取得最高成绩的模型", "随机猜或全猜陶瓷"]
    rows = []
    partial_cols = []
    for k, (title, fn, chance) in enumerate(conds7):
        if k:
            rows.append(None)
        rows.append([title] + [""] * (len(header) - 1))
        for v in ("raw", "norm"):
            r = ["  " + VER_CN[v]]
            for enc in BASELINES:
                c = fn(enc, v)
                r.append("—" if c is None else cell_ms(c, False))
            cs = [(e, fn(e, v)) for e in PRETRAINED]
            ok = [(e, c) for e, c in cs if c and c["status"] == "ok"]
            if not ok:
                r += ["待补", ""]
            else:
                e, c = max(ok, key=lambda t: t[1]["test_mean"])
                r += [f3(c["test_mean"]), DISP[e]]
                if len(ok) < len(cs):
                    partial_cols.append(f"{title}，{VER_CN[v]}")
            r.append(chance)
            rows.append(r)
    A(render(None, header, rows, aligns="l" + "r" * 4 + "lr"))
    if partial_cols:
        A("注：" + "；".join(partial_cols) + " 还有预训练模型没跑完，最高成绩只在已完成的模型中取。")
    A("")

    A("表8  材质四类分类 · 测试物体没见过、材质见过")
    gl = [c["recall_Glass"] for c in C.values() if c["status"] == "ok"]
    AL(desc([
        ("任务", T_TASK_MC), ("数据", T_DATA + T_DATA_MAT), ("划分与测试", T_SPLIT_MC), ("两种输入", T_INPUT),
        ("读出器", "线性读出 = 逻辑回归（一种线性分类器），训练结果是确定的，只算 1 次；神经网络读出 = 含一个 256 维隐藏层的小型多层感知机，"
                   "按验证物体上的成绩提前停止训练，重复训练 3 次，表中为 3 次的平均值。两种读出器在全部候选层上都训练。"),
        ("池化", T_POOL), ("候选层", t_layers(mat_encs)[4:]), ("选池化和层", t_select("逐段正确率")),
        ("基线", t_base(["beats_rand", "logmel"]) + f"全部猜陶瓷 = 不看录音，每段都判为陶瓷（陶瓷物体最多）。"),
        ("指标", "5 份测试的预测拼在一起后计算三个指标。逐段正确率 = 16800 段中判对的比例。四类平均综合分 = 对每种材质分别算综合分，"
                 "再对 4 种材质取平均，不受各材质片段多少的影响；综合分同时兼顾“判得准”和“找得全”，以陶瓷为例，判得准 = 判为陶瓷的"
                 "片段中真是陶瓷的比例，找得全 = 真是陶瓷的片段中被判为陶瓷的比例，综合分取两个比例的调和平均。逐物体正确率 = 每个物体 "
                 "600 段的预测投票，以得票最多的材质作为物体的预测，28 个物体中判对的比例。全部猜陶瓷时三个指标为 "
                 f"{maj['seg_acc']:.3f}、{maj['macro_f1']:.3f}、{maj['obj_acc']:.3f}。"),
        ("玻璃", "玻璃只有 2 个物体，" + (f"表中所有读出器对玻璃片段的判对比例都不超过 {max(gl):.3f}。" if gl else "")),
        ("空白", f"{DISP['logmel']}没有层和池化，选中的池化和层一栏空白。只写平均值。"),
    ]))
    groups = [("", 2)] + [(VER_CN[v], 4) for v in ("raw", "norm")]
    header = ["模型", "读出器"] + ["逐段正确率", "四类平均综合分", "逐物体正确率", "选中的池化和层"] * 2
    rows = []
    for enc in mat_encs:
        if enc == "beats_rand":
            rows.append(None)
        for probe in ("linear", "mlp"):
            r = [DISP[enc] if probe == "linear" else "", PROBE_CN[probe]]
            for v in ("raw", "norm"):
                c = C[(enc, v, probe)]
                if c["status"] == "ok":
                    r += [f3(c["test_mean"]), f3(c["macro_f1"]), f3(c["obj_acc"]), cell_cfg(c)]
                else:
                    r += ["待补", "待补", "待补", ""]
            rows.append(r)
    rows.append(None)
    rows.append(["全部猜陶瓷", ""] + [f3(maj["seg_acc"]), f3(maj["macro_f1"]), f3(maj["obj_acc"]), ""] * 2)
    A(render(groups, header, rows, left_cols=2))
    gaps = [DISP[e] for e in PRETRAINED if any(C[(e, v, p)]["status"] != "ok" for v in ("raw", "norm") for p in ("linear", "mlp"))]
    if gaps:
        A("待补：" + "、".join(gaps) + " 的材质四类分类还没有跑。")
    A("")

    A("表9  按层拆开 · 线性读出与线性投影")
    lay_encs = PRETRAINED + ["beats_rand"]
    AL(desc([
        ("内容", "每个层单独列出测试成绩，用来看物理信息在网络的哪一段最容易读出。层固定后，在两种池化中按验证物体上的成绩选一种。"
                 "只写平均值。"),
        ("池化", T_POOL),
        ("数据", T_DATA + "四档距离分类用 34 个物体；材质实验用材质已知的 28 个物体（陶瓷 14 个、金属 8 个、塑料 4 个、玻璃 2 个）。"),
        ("两种输入", T_INPUT),
        (EXP_DIST["mic7"], T_TASK_DIST + "只用竖杆正中间高度的一个麦克风，每个物体 40 段。" + T_SPLIT_DIST
         + "成绩为线性读出（逻辑回归）的正确率，即判对的片段所占比例，随机猜为 0.25。"),
        ("材质成对判断", T_TASK_MAT + "测试材质训练时没见过 = " + T_SPLIT_MAT["lomo"][len("整种材质留出："):]
         + "测试物体没见过、材质见过 = " + T_SPLIT_MAT["looobj"][len("留出物体："):]
         + "成绩为线性投影（先学一个线性投影，再比较投影后的余弦相似度）的同异材质区分度：" + T_AUC[len("同异材质区分度 = "):]),
        ("基线", t_base(["beats_rand"]) + T_VAL),
    ]))
    groups = [("", 2), (EXP_DIST["mic7"], 2), (EXP_MAT["lomo"], 2), (EXP_MAT["looobj"], 2)]
    header = ["模型", "层"] + ["原始幅值", "峰值归一化"] * 3
    rows = []
    for enc in lay_encs:
        if rows:
            rows.append(None)
        for i, L in enumerate(LAYERS[enc]):
            r = [DISP[enc] if i == 0 else "", f"第 {real_layer(enc, L)} 层"]
            for key in (("dist", "mic7", "raw"), ("dist", "mic7", "norm"), ("mat", "lomo", "raw"), ("mat", "lomo", "norm"),
                        ("mat", "looobj", "raw"), ("mat", "looobj", "norm")):
                x = LAY[(enc, L) + key]
                r.append(f3(x["test"]) if x else "待补")
            rows.append(r)
    A(render(groups, header, rows, left_cols=2))
    A("")

    A("注意事项")
    notes = []
    w_gap = [f"{SUB_CN[s]}{VER_CN[v]}" for s in ("mic7", "allmic") for v in ("raw", "norm")
             if any(D[("whisper", s, v, p)]["status"] != "ok" for p in ("linear", "mlp"))]
    if w_gap:
        notes.append("Whisper-large-v3 的四档距离分类中，" + "、".join(w_gap) + " 还没有跑完，表中写“待补”。")
    if gaps:
        notes.append(f"材质四类分类目前只有 BEATs、{DISP['beats_rand']}和{DISP['logmel']}，" + "、".join(gaps) + " 待补。")
    notes.append("所有池化和层都只按验证物体上的成绩选择，测试物体不参与挑选；所以表中选中的层不一定是测试成绩最高的层，"
                 "好处是数字不会因为“挑了测试上最好的”而偏高。")
    notes.append("四档距离分类的 34 个物体中有 6 个物体材质未知，只参与距离实验，不参与材质实验。")
    notes.append(f"{DISP['rms']}只有一个数，按设计只做四档距离分类的线性读出，不做材质实验。")
    for i, n in enumerate(notes, 1):
        AL(wrap(n, f"{i}. ", "   "))
    txt = "\n".join(T) + "\n"
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(txt)

    write_checks(D, M, C, P, sel, now)
    print(f"写出 {OUT_TXT}（{len(T)} 行）；selected_configs {len(sel)} 行；状态计数 {sel.status.value_counts().to_dict()}")


def write_checks(D, M, C, P, sel, now):
    L = []
    A = L.append
    A(f"# 核对记录（build_final.py 自动生成，{now:%Y-%m-%d %H:%M}）")
    A("")
    A("口径见 PLAN.md §2。本文件给内部核对用，允许代号与路径。")
    A("")
    A("## 1 数据来源与新旧合并")
    A("")
    srcs = sel.groupby(["source_csv", "origin"]).size().reset_index(name="n_cells")
    for r in srcs.itertuples():
        ex = os.path.exists(r.source_csv)
        n = len(load_csv(r.source_csv)) if ex else 0
        A(f"- [{r.origin}] `{r.source_csv}`：{'存在' if ex else '不存在'}，{n} 行，供 {r.n_cells} 个格子")
    A(f"- ri_probe_new 根目录 `{NEW}`：{'存在' if os.path.isdir(NEW) else '不存在'}")
    A("- 合并规则：whisper 距离 raw/mic7、norm/allmic、raw/allmic 只读 distance_whisper_fill（旧 distance_l4812_enc2 的 whisper raw/mic7 20 行"
      "不进正式表）；whisper norm/mic7 仍用旧 distance_l4812_enc2_norm_mic7；材质四类 audiomae/ast/whisper/qwenomni 只读 material_multiclass_enc。"
      "每个格子只来自一个 results.csv。")
    A("")
    st = sel.groupby(["experiment", "status"]).size().unstack(fill_value=0)
    A("## 2 格子状态计数")
    A("")
    A("```")
    A(st.to_string())
    A("```")
    bad = sel[sel.status != "ok"]
    if len(bad):
        A("")
        A("非 ok 格子：")
        for r in bad.itertuples():
            A(f"- {r.experiment} {r.encoder}/{r.version}/{r.subset_or_split}/{r.readout}：{r.status}（{r.n_runs_all_candidates}/{r.n_runs_expected} 行；{r.detail}）")
    A("")

    A("## 3 与旧 summary.csv（按验证集选层）一致性")
    A("")
    A("旧 summary.csv 的粒度是 (encoder,version,subset/split,pool,probe/head)：固定池化、按 val 选层（平局取小层）。"
      "这里用同一份 results.csv 按同口径复算每一行，比较选中层与测试均值。")
    A("")
    tot, mism = 0, []
    for d in ("distance_l4812", "distance_l4812_norm_mic7", "distance_l4812_enc", "distance_l4812_enc_norm_mic7"):
        sm = load_csv(os.path.join(OLD, d, "summary.csv"))
        df = load_csv(os.path.join(OLD, d, "results.csv"))
        for r in sm.itertuples():
            s = df[(df.encoder == r.encoder) & (df.version == r.version) & (df.subset == r.subset) & (df.pool == r.pool) & (df.probe == r.probe)]
            g = s.groupby("layer").agg(val=("val_acc", "mean"), test=("acc", "mean"), std=("acc", "std")).reset_index()
            best = g[g.val >= g.val.max() - TOL].sort_values("layer").iloc[0]
            tot += 1
            if int(best.layer) != r.best_layer_by_val or abs(best.test - r.acc_mean) > 1e-9 or abs(best["std"] - r.acc_std) > 1e-9:
                mism.append(f"{d}: {r.encoder}/{r.version}/{r.subset}/{r.pool}/{r.probe} 复算层 {int(best.layer)} vs 旧 {r.best_layer_by_val}")
    A(f"- 距离：抽查 4 个目录 summary.csv 共 {tot} 行，复算一致 {tot - len(mism)} 行。")
    for m in mism:
        A(f"  - 不一致：{m}")
    tot2, mism2 = 0, []
    for d in ("material_l4812", "material_l4812_enc", "material_l4812_enc2"):
        sm = load_csv(os.path.join(OLD, d, "summary.csv"))
        df = load_csv(os.path.join(OLD, d, "results.csv"))
        for r in sm.itertuples():
            s = df[(df.encoder == r.encoder) & (df.version == r.version) & (df.pool == r.pool) & (df["head"] == r.head) & (df.split == r.split)]
            g = s.groupby("layer").agg(val=("val_auroc", "mean"), test=("auroc", "mean")).reset_index()
            best = g[g.val >= g.val.max() - TOL].sort_values("layer").iloc[0]
            tot2 += 1
            if int(best.layer) != r.best_layer or abs(best.test - r.auroc_mean) > 1e-9:
                mism2.append(f"{d}: {r.encoder}/{r.version}/{r.pool}/{r.head}/{r.split} 复算层 {int(best.layer)} 测试 {best.test:.4f} vs 旧 {r.best_layer} {r.auroc_mean:.4f}")
    A(f"- 材质成对：3 个目录 summary.csv 共 {tot2} 行，复算一致 {tot2 - len(mism2)} 行。")
    for m in mism2:
        A(f"  - 不一致：{m}")
    sm = load_csv(os.path.join(MC_OLD, "summary.csv"))
    df = load_csv(os.path.join(MC_OLD, "results.csv"))
    tot3, mism3 = 0, []
    for (enc, ver, pool, probe), gg in sm[sm.encoder != "majority"].groupby(["encoder", "version", "pool", "probe"]):
        s = df[(df.encoder == enc) & (df.version == ver) & (df.pool == pool) & (df.probe == probe)]
        g = s.groupby("layer").val_acc.mean()
        L_ = int(min(g.index[g >= g.max() - TOL]))
        old = int(gg[gg.val_selected == 1].layer.iloc[0])
        tot3 += 1
        if L_ != old:
            mism3.append(f"{enc}/{ver}/{pool}/{probe}: 复算 {L_} vs 旧 {old}")
    A(f"- 材质四类：summary.csv 的 val_selected 共 {tot3} 组，复算一致 {tot3 - len(mism3)} 组。" + ("" if not mism3 else " 不一致：" + "；".join(mism3)))
    mm = []
    for (enc, sub, ver, probe), c in D.items():
        if probe != "mlp" or c["status"] != "ok" or enc == "logmel":
            continue
        dd, origin, s = dist_rows(enc, ver, sub, "linear")
        for pool in POOLS[enc]:
            g = s[s.pool == pool].groupby("layer").val_acc.mean()
            L_ = int(min(g.index[g >= g.max() - TOL]))
            mj = load_json(os.path.join(dd, "mlp_layers.json")) or {}
            if mj.get(f"{enc}|{ver}|{sub}|{pool}") != L_:
                mm.append(f"{enc}/{ver}/{sub}/{pool}: mlp_layers {mj.get(f'{enc}|{ver}|{sub}|{pool}')} vs 线性 val 最佳 {L_}")
    A(f"- 距离 mlp_layers.json 与线性按 val 选层复算：" + ("全部一致。" if not mm else "不一致 " + "；".join(mm)))
    mm = []
    for (enc, split, ver, head), c in M.items():
        if head != "H2" or enc == "logmel":
            continue
        dd, s = mat_rows(enc, ver, split, "H1")
        sj = load_json(os.path.join(dd, "h2_layer_selection.json"))
        for pool in POOLS[enc]:
            g = s[s.pool == pool].groupby("layer").val_auroc.mean()
            L_ = int(min(g.index[g >= g.max() - TOL]))
            if sj[f"{enc}/{ver}/{pool}/{split}"]["layer"] != L_:
                mm.append(f"{enc}/{ver}/{pool}/{split}")
    A(f"- 材质 h2_layer_selection.json 与 H1 按 val 选层复算：" + ("全部一致。" if not mm else "不一致 " + "；".join(mm)))
    for f in sorted(glob.glob(os.path.join(NEW, "**", "summary*.csv"), recursive=True)):
        A(f"- 新目录 summary 文件：`{f}`（存在；如需逐行核对，按 ri_distance_probe.stage_summary 同口径比较）")
    A("")

    A("## 4 打乱标签检验配置 vs 新口径选中配置（norm/mic7/linear）")
    A("")
    for enc in PRETRAINED:
        p, c = P.get(enc), D[(enc, "mic7", "norm", "linear")]
        if not p:
            A(f"- {enc}: 无 perm json")
            continue
        same = c["status"] == "ok" and (p["pool"], p["layer"]) == (c["pool"], c["layer"])
        A(f"- {enc}: 检验 {p['pool']}/存储层{p['layer']}（selected_by={p['selected_by']}，seed {p['seed']}，{p['perm_mode']}，"
          f"obs {p['observed']:.4f}，null 均值 {p['null_mean']:.4f}，q95 {p['null_q95']:.4f}，p {p['p']:.6f}）；"
          f"新口径选中 {c.get('pool')}/存储层{c.get('layer')} → {'相同' if same else '不同'}")
    A("")

    A("## 5 新口径（验证集选配置）与旧汇总大表（测试集 oracle）的差")
    A("")
    A("旧表 = material_and_distance_summary.txt（result_cells.csv）。差 = 新 − 旧。层号为真实层。")
    A("旧表材质列是在 version×pool×层 上按测试取最大，这里与“同 version”的新格子比较，并列出另一 version 的新值。")
    A("")
    oc = pd.read_csv(ORACLE_CELLS)
    A("### 5.1 距离（旧表 A 线性/MLP = norm/mic7；旧表 B 线性 = raw/mic7、norm/allmic、raw/allmic）")
    A("")
    A("| 编码器 | 条件 | 读出 | 旧 oracle | 旧配置 | 新口径 | 新配置 | 差 |")
    A("|---|---|---|---|---|---|---|---|")
    comp_rows = []
    for r in oc[oc.table.isin(["A", "B"])].itertuples():
        if r.col in ("within1", "perm_p"):
            continue
        if r.table == "A":
            ver, sub, probe = "norm", "mic7", r.col
        else:
            ver, sub = r.col.split("_")
            probe = "linear"
        c = D.get((r.encoder, sub, ver, probe))
        old = r.mean if r.status == "ok" else None
        oldcfg = f"{r.pool}/L{real_layer(r.encoder, r.layer)}" if r.status == "ok" and isinstance(r.pool, str) and r.pool != "na" else ("—" if r.status == "ok" else r.status)
        new = c.get("test_mean") if c and c["status"] == "ok" else None
        newcfg = (f"{c['pool']}/L{real_layer(r.encoder, c['layer'])}" if c["pool"] != "na" else "—") if new is not None else c["status"]
        dif = f"{new - old:+.3f}" if (new is not None and old is not None) else ""
        A(f"| {r.encoder} | {ver}/{sub} | {probe} | {'' if old is None else f'{old:.3f}'} | {oldcfg} | {'' if new is None else f'{new:.3f}'} | {newcfg} | {dif} |")
        comp_rows.append(dict(kind="距离", encoder=r.encoder, cond=f"{ver}/{sub}", readout=probe, oracle=old, oracle_cfg=oldcfg,
                              new=new, new_cfg=newcfg, diff=(new - old) if (new is not None and old is not None) else None,
                              oracle_recomputed=c.get("oracle_test") if c else None))
    A("")
    A("### 5.2 材质成对（旧表 C：H0/H1/H2 × lomo/looobj，oracle 跨 version）")
    A("")
    A("| 编码器 | 划分 | 头 | 旧 oracle | 旧配置 | 新口径同 version | 新配置 | 差 | 新口径另一 version |")
    A("|---|---|---|---|---|---|---|---|---|")
    for r in oc[oc.table == "C"].itertuples():
        if r.encoder == "rms":
            continue
        head, split = r.col.split("_")
        if r.status != "ok":
            continue
        ver = r.version
        other = "raw" if ver == "norm" else "norm"
        c, c2 = M[(r.encoder, split, ver, head)], M[(r.encoder, split, other, head)]
        oldcfg = f"{ver}/{r.pool}/L{real_layer(r.encoder, r.layer)}" if r.pool != "na" else f"{ver}/—"
        newcfg = (f"{ver}/{c['pool']}/L{real_layer(r.encoder, c['layer'])}" if c["pool"] != "na" else f"{ver}/—")
        A(f"| {r.encoder} | {split} | {head} | {r.mean:.3f} | {oldcfg} | {c['test_mean']:.3f} | {newcfg} | {c['test_mean'] - r.mean:+.3f} | {other} {c2['test_mean']:.3f} |")
        comp_rows.append(dict(kind="材质成对", encoder=r.encoder, cond=f"{split}", readout=head, oracle=r.mean, oracle_cfg=oldcfg,
                              new=c["test_mean"], new_cfg=newcfg, diff=c["test_mean"] - r.mean,
                              oracle_recomputed=max(c["oracle_test"], c2["oracle_test"])))
    cr = pd.DataFrame(comp_rows)
    cr.to_csv(os.path.join(FIN, "oracle_comparison.csv"), index=False)
    ok = cr.dropna(subset=["oracle", "oracle_recomputed"])
    A("")
    A(f"- 旧 oracle 数字用本脚本从同一 results.csv 复算（按测试取最大）：{len(ok)} 格，最大绝对差 {np.abs(ok.oracle - ok.oracle_recomputed).max():.2e}。")
    d_ = cr.dropna(subset=["diff"])
    for k, g in d_.groupby("kind"):
        A(f"- {k}：可比 {len(g)} 格，差的均值 {g['diff'].mean():+.4f}，最小 {g['diff'].min():+.4f}，最大 {g['diff'].max():+.4f}；"
          f"配置与 oracle 相同的 {int((g.new_cfg == g.oracle_cfg).sum())} 格。")
    A("- 注：材质成对 H0（余弦，不训练）的 val_auroc 是在验证对上算的余弦 AUROC；四类分类的报告值为 5 折拼接后的指标（summary.csv），"
      "material_classification.csv 另给逐折均值。")
    A("")
    old20 = load_csv(os.path.join(OLD, "distance_l4812_enc2", "results.csv"))
    old20 = old20[(old20.encoder == "whisper") & (old20.version == "raw") & (old20.subset == "mic7")]
    A("## 6 Whisper raw/mic7 旧 20 行 vs 新完整结果")
    A("")
    new_df = load_csv(os.path.join(WHISPER_FILL, "results.csv"))
    if new_df is None:
        A(f"- 新结果不存在（{WHISPER_FILL}/results.csv），该格待补；旧 20 行的配置："
          + "；".join(f"{p}/L{real_layer('whisper', l)}/{pr} {n} 行" for (p, l, pr), n in old20.groupby(['pool', 'layer', 'probe']).size().items()))
    else:
        key = ["encoder", "version", "subset", "pool", "layer", "probe", "fold", "seed"]
        m = old20.merge(new_df, on=key, suffixes=("_old", "_new"))
        A(f"- 共同键 {len(m)} 行，acc 最大绝对差 {np.abs(m.acc_old - m.acc_new).max() if len(m) else float('nan'):.4f}，"
          f"均值差 {(m.acc_new - m.acc_old).mean() if len(m) else float('nan'):+.4f}")
    A("")
    with open(CHECK_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
