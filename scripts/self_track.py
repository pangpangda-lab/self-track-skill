#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
self-track 最小可运行实现
=========================
状态记录 -> 三维打分 -> 日记生成 -> 打分校准 -> 基线/偏差检测 -> 周复盘

设计铁律（代码层面强制，不靠自觉）：
1. 字段允许 null，缺失只登记不追问
2. 日记固定四段，措辞只用事实与对比，禁止评价词
3. 前 14 天冷启动，只记录，不提醒、不下结论
4. 偏差提醒一周最多 1 次

用法：
  python self_track.py new    --date 2026-11-04 --json payload.json
  python self_track.py new    --date 2026-11-04 --raw "今天好累"
  python self_track.py judge  --date 2026-11-04 --score 准 --reason ""
  python self_track.py baseline
  python self_track.py check
  python self_track.py weekly --week 2026-W45
  python self_track.py index
  python self_track.py show   --date 2026-11-04
"""
import argparse
import json
import os
import re
import statistics
import sys
from datetime import date, datetime, timedelta

DEFAULT_ROOT = "/Coze/Drive/扣子/data/self"

# ---------- 权重（与 references/dimensions.md 必须一致） ----------
DIM_WEIGHTS = {"study": 0.50, "body": 0.30, "mood": 0.20}

STUDY_SUB = {"hours": 0.50, "completion": 0.30, "efficiency": 0.20}
BODY_SUB = {"sleep_hours": 0.25, "sleep_quality": 0.15,
            "fatigue": 0.20, "energy": 0.25, "symptoms": 0.15}
MOOD_SUB = {"level": 0.85, "events": 0.15}

# 用户原话里自己点出的未完成项 → 明天的最小启动动作（只匹配明确的说法，不猜）
UNDONE_TIPS = [
    (re.compile(r"没背单词|单词(还)?没|没背英语|英语没"),
     "明天先补 15 分钟单词，只背一组就收。"),
    (re.compile(r"没刷题|题(还)?没做|没做题"),
     "明天先做 5 道题就收，不用做完整套。"),
]

# ---------- 分段映射表 ----------
T_STUDY_HOURS = [(0, 15), (1, 40), (2, 55), (3, 70), (4, 80), (5, 88), (6, 92), (8, 95)]
T_SLEEP_HOURS = [(4, 15), (5, 32), (6, 50), (6.5, 62), (7, 75), (7.5, 85), (8, 90), (9, 85), (10, 70)]

NEG_WORDS = ["吵架", "焦虑", "崩", "哭", "难受", "压力", "烦", "失眠", "批评", "挂科",
             "失望", "委屈", "害怕", "被骂", "拖延", "内疚", "空虚"]
POS_WORDS = ["开心", "顺利", "完成", "进步", "表扬", "放松", "见朋友", "好吃", "踏实",
             "有精神", "解决了", "想通", "不错", "舒服"]

WEEKDAY_CN = "一二三四五六日"


# ======================= 基础工具 =======================
def interp(x, table):
    """分段线性插值"""
    if x is None:
        return None
    if x <= table[0][0]:
        return float(table[0][1])
    if x >= table[-1][0]:
        return float(table[-1][1])
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return None


def wavg(pairs):
    """按权重加权平均，自动忽略 None 并重归一化；全空返回 None"""
    total_w, acc = 0.0, 0.0
    for val, w in pairs:
        if val is None:
            continue
        total_w += w
        acc += val * w
    if total_w == 0:
        return None
    return acc / total_w


def clock_to_min(s):
    """'23:30' -> 从 18:00 起的分钟数（跨零点单调递增）；无法解析返回 None"""
    if not s or not isinstance(s, str):
        return None
    m = re.match(r"^\s*(\d{1,2})\s*[:：]\s*(\d{2})", s)
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    if h > 23 or mi > 59:
        return None
    return (h * 60 + mi - 18 * 60) % 1440


def min_to_clock(v):
    if v is None:
        return None
    total = (int(round(v)) + 18 * 60) % 1440
    return "%02d:%02d" % (total // 60, total % 60)


def sleep_hours_from(rec):
    """优先用显式 hours，否则由 bed/wake 推算（考虑跨零点）"""
    sl = rec.get("sleep") or {}
    if sl.get("hours") not in (None, ""):
        try:
            return float(sl["hours"])
        except (TypeError, ValueError):
            pass
    b, w = clock_to_min(sl.get("bed_time")), clock_to_min(sl.get("wake_time"))
    if b is not None and w is not None:
        dur = (w - b) % 1440 / 60.0
        if 0 < dur <= 16:
            return round(dur, 2)
    return None


def norm_1_5(v):
    """1-5 量表 -> 0-100"""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if v < 1 or v > 5:
        return None
    return (v - 1) / 4.0 * 100


def norm_completion(v):
    """完成度：允许 0-1 或 0-100"""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if 0 <= v <= 1:
        return v * 100
    if 1 < v <= 100:
        return v
    return None


def json_load(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def json_save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def f1(x):
    return None if x is None else round(x, 1)


# ======================= 打分 =======================
def score_record(rec):
    """返回 {'study':float|None,'body':...,'mood':...,'total':...,'basis':{...}}"""
    st = rec.get("study") or {}
    bd = rec.get("body") or {}
    md = rec.get("mood") or {}
    sl = rec.get("sleep") or {}

    # --- 学习 ---
    s_hours = None
    if st.get("hours") not in (None, ""):
        try:
            s_hours = float(st["hours"])
        except (TypeError, ValueError):
            s_hours = None
    v_hours = interp(s_hours, T_STUDY_HOURS) if s_hours is not None else None
    v_comp = norm_completion(st.get("completion"))
    v_eff = norm_1_5(st.get("efficiency"))
    study = wavg([(v_hours, STUDY_SUB["hours"]),
                  (v_comp, STUDY_SUB["completion"]),
                  (v_eff, STUDY_SUB["efficiency"])])

    # --- 身体 ---
    sh = sleep_hours_from(rec)
    v_sh = interp(sh, T_SLEEP_HOURS) if sh is not None else None
    v_sq = norm_1_5(sl.get("quality"))
    v_fa = norm_1_5(bd.get("fatigue"))
    if v_fa is not None:  # fatigue 反向：1=不累 得分高
        v_fa = 100 - v_fa
    v_en = norm_1_5(bd.get("energy"))
    syms = [s for s in (bd.get("symptoms") or []) if s]
    v_sym = max(0.0, 100.0 - 10.0 * len(syms)) if syms else None
    body = wavg([(v_sh, BODY_SUB["sleep_hours"]),
                 (v_sq, BODY_SUB["sleep_quality"]),
                 (v_fa, BODY_SUB["fatigue"]),
                 (v_en, BODY_SUB["energy"]),
                 (v_sym, BODY_SUB["symptoms"])])

    # --- 情绪 ---
    v_lv = norm_1_5(md.get("level"))
    evs = [e for e in (md.get("events") or []) if e]
    v_ev = None
    if evs:
        pos = sum(1 for e in evs if any(k in e for k in POS_WORDS))
        neg = sum(1 for e in evs if any(k in e for k in NEG_WORDS))
        v_ev = max(0.0, min(100.0, 50.0 + 5.0 * pos - 5.0 * neg))
    mood = wavg([(v_lv, MOOD_SUB["level"]), (v_ev, MOOD_SUB["events"])])

    total = wavg([(study, DIM_WEIGHTS["study"]),
                  (body, DIM_WEIGHTS["body"]),
                  (mood, DIM_WEIGHTS["mood"])])

    basis = {
        "study": _basis_study(s_hours, st, v_hours, v_comp, v_eff),
        "body": _basis_body(sh, sl, bd, syms, v_sh, v_sq, v_fa, v_en),
        "mood": _basis_mood(md, evs, v_lv, v_ev),
    }
    return {"study": f1(study), "body": f1(body), "mood": f1(mood),
            "total": f1(total), "basis": basis}


def _basis_study(h, st, v_h, v_c, v_e):
    if h is None and v_c is None and v_e is None:
        return "学习：今天没有相关信息"
    parts = []
    if h is not None:
        parts.append("%.1f 小时（该项 %d 分）" % (h, round(v_h)))
    if v_c is not None:
        parts.append("完成度 %s（%d 分）" % (st.get("completion"), round(v_c)))
    if v_e is not None:
        parts.append("自评效率 %s/5（%d 分）" % (st.get("efficiency"), round(v_e)))
    subj = "、".join(st.get("subjects") or [])
    head = "学习：" + ("科目 " + subj + "，" if subj else "")
    return head + "；".join(parts)


def _basis_body(sh, sl, bd, syms, v_sh, v_sq, v_fa, v_en):
    if all(x is None for x in (v_sh, v_sq, v_fa, v_en)) and not syms:
        return "身体：今天没有相关信息"
    parts = []
    if sh is not None:
        parts.append("睡眠 %.1f 小时（%d 分）" % (sh, round(v_sh)))
    if v_sq is not None:
        parts.append("睡眠质量 %s/5（%d 分）" % (sl.get("quality"), round(v_sq)))
    if v_fa is not None:
        parts.append("疲劳 %s/5（%d 分，反向计分）" % (bd.get("fatigue"), round(v_fa)))
    if v_en is not None:
        parts.append("精力 %s/5（%d 分）" % (bd.get("energy"), round(v_en)))
    if syms:
        parts.append("症状 %d 项（-10 分/项，封顶 -30）" % len(syms))
    return "身体：" + "；".join(parts)


def _basis_mood(md, evs, v_lv, v_ev):
    if v_lv is None and v_ev is None:
        return "情绪：今天没有相关信息"
    parts = []
    if v_lv is not None:
        parts.append("情绪 %s/5（%d 分）" % (md.get("level"), round(v_lv)))
    if v_ev is not None:
        parts.append("提到 %d 件事（%d 分）" % (len(evs), round(v_ev)))
    return "情绪：" + "；".join(parts)


# ======================= 缺失字段 =======================
def compute_missing(rec):
    miss = []
    sl, bd, st, md = (rec.get("sleep") or {}, rec.get("body") or {},
                      rec.get("study") or {}, rec.get("mood") or {})
    for k in ("bed_time", "wake_time", "hours", "quality"):
        if sl.get(k) in (None, ""):
            miss.append("sleep." + k)
    for k in ("fatigue", "energy"):
        if bd.get(k) is None:
            miss.append("body." + k)
    if not bd.get("symptoms"):
        miss.append("body.symptoms")
    if not st.get("subjects"):
        miss.append("study.subjects")
    for k in ("hours", "completion", "efficiency"):
        if st.get(k) is None:
            miss.append("study." + k)
    if md.get("level") is None:
        miss.append("mood.level")
    if not md.get("events"):
        miss.append("mood.events")
    return miss


# ======================= 日记生成 =======================
SIGNAL_NONE = "今天没有特别信号"


def build_diary(rec, sc, baseline=None, cold_start=True):
    d = rec["date"]
    dt = datetime.strptime(d, "%Y-%m-%d")
    wd = "周" + WEEKDAY_CN[dt.weekday()]
    sec1 = _sec1(rec)
    sec2 = _sec2(sc)
    sec3 = _sec3(rec, sc, baseline, cold_start)
    sec4 = _sec4(rec, sc)
    lines = [
        "# %s %s" % (d, wd),
        "",
        "## 1. 今天发生了什么",
        sec1,
        "",
        "## 2. 状态怎么样",
        sec2,
        "",
        "## 3. 一个值得注意的信号",
        sec3,
        "",
        "## 4. 明天一个建议",
        sec4,
        "",
        "---",
        "今天这段，准不准？（准 / 部分准 / 不准，可加一句为什么）",
    ]
    return "\n".join(lines)


def _sec1(rec):
    out = []
    sl, bd, st, md = (rec.get("sleep") or {}, rec.get("body") or {},
                      rec.get("study") or {}, rec.get("mood") or {})
    if sl.get("bed_time") or sl.get("wake_time"):
        bits = []
        if sl.get("bed_time"):
            bits.append("入睡 %s" % sl["bed_time"])
        if sl.get("wake_time"):
            bits.append("起床 %s" % sl["wake_time"])
        sh = sleep_hours_from(rec)
        if sh is not None:
            bits.append("睡眠 %.1f 小时" % sh)
        if sl.get("quality") is not None:
            bits.append("睡眠质量 %s/5" % sl["quality"])
        out.append("· 睡眠：" + "，".join(bits))
    elif sleep_hours_from(rec) is not None:
        out.append("· 睡眠：%.1f 小时" % sleep_hours_from(rec))

    if st.get("subjects") or st.get("hours") is not None:
        bits = []
        if st.get("subjects"):
            bits.append("科目 " + "、".join(st["subjects"]))
        if st.get("hours") is not None:
            bits.append("%s 小时" % st["hours"])
        if st.get("completion") is not None:
            bits.append("完成度 %s" % st["completion"])
        if st.get("efficiency") is not None:
            bits.append("自评效率 %s/5" % st["efficiency"])
        out.append("· 学习：" + "，".join(bits))

    if bd.get("fatigue") is not None or bd.get("energy") is not None or bd.get("symptoms"):
        bits = []
        if bd.get("fatigue") is not None:
            bits.append("疲劳 %s/5" % bd["fatigue"])
        if bd.get("energy") is not None:
            bits.append("精力 %s/5" % bd["energy"])
        if bd.get("symptoms"):
            bits.append("症状：" + "、".join(bd["symptoms"]))
        out.append("· 身体：" + "，".join(bits))

    if md.get("level") is not None or md.get("events"):
        bits = []
        if md.get("level") is not None:
            bits.append("情绪 %s/5" % md["level"])
        if md.get("events"):
            bits.append("提到：" + "；".join(md["events"]))
        out.append("· 情绪：" + "，".join(bits))

    raw = (rec.get("raw") or "").strip()
    if raw:
        out.append("")
        out.append("原话：「%s」" % raw.replace("\n", " / "))
    if not out or (len(out) == 2 and raw):
        out.append("今天只留下上面这一句话，没有更多细节。")
    return "\n".join(out)


def _sec2(sc):
    def cell(v):
        return "—" if v is None else "%d" % round(v)
    head = "综合 %s ｜ 学习 %s（权重 50%%）｜ 身体 %s（30%%）｜ 情绪 %s（20%%）" % (
        cell(sc["total"]), cell(sc["study"]), cell(sc["body"]), cell(sc["mood"]))
    rows = [head, "", "依据："]
    for k in ("study", "body", "mood"):
        rows.append("· " + sc["basis"][k])
    if sc["total"] is None:
        rows.append("")
        rows.append("（今天没有可用于打分的字段，综合分留空。）")
    return "\n".join(rows)


def _sec3(rec, sc, baseline, cold_start):
    """信号：冷启动期只用当天绝对事实；基线成熟后可用 z 分数挑最偏的一维"""
    sl, bd, md = (rec.get("sleep") or {}, rec.get("body") or {}, rec.get("mood") or {})
    sh = sleep_hours_from(rec)

    cands = []
    if sh is not None and sh < 6:
        cands.append("睡眠 %.1f 小时，低于 6 小时。" % sh)
    if bd.get("fatigue") is not None and bd.get("energy") is not None:
        try:
            if float(bd["fatigue"]) >= 4 and float(bd["energy"]) <= 2:
                cands.append("疲劳 %s/5 与精力 %s/5 同时出现。" % (bd["fatigue"], bd["energy"]))
        except (TypeError, ValueError):
            pass
    if md.get("level") is not None:
        try:
            if float(md["level"]) <= 2 and md.get("events"):
                cands.append("情绪 %s/5，当天提到「%s」。" % (md["level"], md["events"][0]))
        except (TypeError, ValueError):
            pass
    if sh is not None and sh < 6.5 and (rec.get("study") or {}).get("hours") not in (None, ""):
        try:
            if float(rec["study"]["hours"]) >= 4:
                cands.append("学习 %s 小时，同时睡眠 %.1f 小时。" % (rec["study"]["hours"], sh))
        except (TypeError, ValueError):
            pass

    if not cold_start and baseline:
        z = _max_abs_z(rec, sc, baseline)
        if z and abs(z[1]) >= 1.5:
            cands.insert(0, z[2])

    if not cands:
        return SIGNAL_NONE
    return cands[0]


def _max_abs_z(rec, sc, baseline):
    mets = (baseline.get("metrics") or {})
    best = None
    for k, label in (("study", "学习"), ("body", "身体"), ("mood", "情绪"), ("total", "综合")):
        m = mets.get(k) or {}
        mean, sd = m.get("mean"), m.get("sd")
        v = sc.get(k)
        if mean is None or not sd or v is None:
            continue
        z = (v - mean) / sd
        if best is None or abs(z) > abs(best[1]):
            best = (k, z, "%s %d 分，近 14 天均值 %.1f、标准差 %.1f，偏离 %.1f 个标准差。"
                    % (label, round(v), mean, sd, z))
    return best


def _sec4(rec, sc):
    """建议：只给一条，必须是具体可执行的小动作"""
    sl, bd, st, md = (rec.get("sleep") or {}, rec.get("body") or {},
                      rec.get("study") or {}, rec.get("mood") or {})
    sh = sleep_hours_from(rec)
    bmin = clock_to_min(sl.get("bed_time"))
    s_hours = None
    try:
        if st.get("hours") not in (None, ""):
            s_hours = float(st["hours"])
    except (TypeError, ValueError):
        pass

    if (sh is not None and sh < 6) or (bmin is not None and bmin >= 7 * 60):
        return "明晚把手机放到书桌充电，不要带上床。"
    if bd.get("symptoms"):
        return "明天把「%s」出现的时间点和当时在做的事各记一行，只记时间点。" % bd["symptoms"][0]
    # 用户自己在原话里点出「某项没做」，这是最具体的行动线索，优先于通用兜底
    raw = str(rec.get("raw") or "")
    for _pat, _tip in UNDONE_TIPS:
        if _pat.search(raw):
            return _tip
    if s_hours == 0:
        return "明天先做 20 分钟最小启动：打开错题本，只做 5 道题就收。"
    if bd.get("fatigue") is not None and s_hours is not None:
        try:
            if float(bd["fatigue"]) >= 4 and s_hours >= 4:
                return "明天午饭后加一次 20 分钟平躺闭眼，不刷手机。"
        except (TypeError, ValueError):
            pass
    if md.get("level") is not None:
        try:
            if float(md["level"]) <= 2:
                return "明天给一个具体的人发一条消息，约 10 分钟聊两句。"
        except (TypeError, ValueError):
            pass
    if s_hours is not None and s_hours >= 5:
        return "明天在学完最后一段后，先写 3 行小结再合书。"
    return "明天在 23:00 前把当天那句话说完，不用组织语言。"


# ======================= 基线 =======================
def load_all_daily(root):
    ddir = os.path.join(root, "daily")
    if not os.path.isdir(ddir):
        return []
    out = []
    for fn in sorted(os.listdir(ddir)):
        if not fn.endswith(".json"):
            continue
        rec = json_load(os.path.join(ddir, fn), None)
        if rec and rec.get("date"):
            out.append(rec)
    return out


def compute_baseline(root, window=14, today=None):
    recs = load_all_daily(root)
    old = json_load(os.path.join(root, "baseline.json"), {}) or {}
    if not recs:
        b = {
            "window_days": window, "computed_at": _now(),
            "days_total": 0, "days_with_data": 0,
            "cold_start": True, "cold_start_until": None,
            "metrics": {}, "extra": {},
            "alerts": old.get("alerts", []),
            "suspended_layers": old.get("suspended_layers", []),
        }
        json_save(os.path.join(root, "baseline.json"), b)
        return b

    first = min(r["date"] for r in recs)
    cold_until = (datetime.strptime(first, "%Y-%m-%d") + timedelta(days=window - 1)).strftime("%Y-%m-%d")
    ref = today or max(r["date"] for r in recs)
    end = datetime.strptime(ref, "%Y-%m-%d")
    start = (end - timedelta(days=window - 1)).strftime("%Y-%m-%d")
    win = [r for r in recs if start <= r["date"] <= ref]

    scored = [(r, score_record(r)) for r in win]
    metrics = {}
    for k in ("study", "body", "mood", "total"):
        vals = [s[k] for _, s in scored if s[k] is not None]
        if len(vals) >= 2:
            metrics[k] = {"mean": round(statistics.fmean(vals), 2),
                          "sd": round(statistics.stdev(vals), 2),
                          "n": len(vals)}
        elif len(vals) == 1:
            metrics[k] = {"mean": round(vals[0], 2), "sd": None, "n": 1}
        else:
            metrics[k] = {"mean": None, "sd": None, "n": 0}

    bed = [clock_to_min((r.get("sleep") or {}).get("bed_time")) for r in win]
    bed = [x for x in bed if x is not None]
    extra = {}
    if len(bed) >= 2:
        extra["bed_time_minutes"] = {
            "mean": round(statistics.fmean(bed), 1),
            "sd": round(statistics.stdev(bed), 1),
            "n": len(bed),
            "mean_clock": min_to_clock(statistics.fmean(bed)),
        }

    b = {
        "window_days": window,
        "computed_at": _now(),
        "window": [start, ref],
        "days_total": len(recs),
        "days_with_data": sum(1 for _, s in scored if s["total"] is not None),
        "cold_start": ref <= cold_until,
        "cold_start_until": cold_until,
        "first_record": first,
        "metrics": metrics,
        "extra": extra,
        "alerts": old.get("alerts", []),
        "suspended_layers": old.get("suspended_layers", []),
    }
    json_save(os.path.join(root, "baseline.json"), b)
    return b


# ======================= 偏差检测 =======================
def _week_key(d):
    y, w, _ = datetime.strptime(d, "%Y-%m-%d").isocalendar()
    return "%d-W%02d" % (y, w)


def detect_deviation(root, today=None, force=False):
    """返回 {'alerts':[...], 'suppressed':[...], 'cold_start':bool, 'reason':str}"""
    b = compute_baseline(root, today=today)
    recs = load_all_daily(root)
    if not recs:
        return {"alerts": [], "suppressed": [], "cold_start": True,
                "reason": "还没有任何记录"}
    ref = today or max(r["date"] for r in recs)
    if b.get("cold_start") and not force:
        return {"alerts": [], "suppressed": [], "cold_start": True,
                "reason": "冷启动期内（截至 %s），只记录不提醒" % b.get("cold_start_until")}

    # 按日期取最近 14 天，用于连续下滑判断
    byd = {r["date"]: score_record(r) for r in recs}
    days = sorted(d for d in byd if d <= ref)
    if not days:
        return {"alerts": [], "suppressed": [], "cold_start": False,
                "reason": "查询日之前没有记录"}
    if ref not in byd:          # 查询日没记录 -> 用之前最近一天评估
        ref = days[-1]
    cands = []

    # 规则 A：单维偏离基线 > 1.5 SD
    for k, label in (("study", "学习"), ("body", "身体"), ("mood", "情绪")):
        m = (b.get("metrics") or {}).get(k) or {}
        mean, sd = m.get("mean"), m.get("sd")
        v = byd[ref].get(k)
        if mean is None or not sd or v is None:
            continue
        z = (v - mean) / sd
        if abs(z) > 1.5:
            direction = "低" if z < 0 else "高"
            cands.append({
                "rule": "A-单维偏离", "dim": k, "z": round(z, 2),
                "text": "今天%s %d 分，近 %d 天均值 %.1f 分、标准差 %.1f，偏离 %.1f 个标准差（偏%s）。"
                        % (label, round(v), m.get("n", 0), mean, sd, abs(z), direction)
            })

    # 规则 B：连续 3 天同方向下滑
    for k, label in (("study", "学习"), ("body", "身体"), ("mood", "情绪")):
        last3 = days[-3:]
        contiguous = len(last3) == 3 and all(
            (datetime.strptime(last3[i + 1], "%Y-%m-%d")
             - datetime.strptime(last3[i], "%Y-%m-%d")).days == 1 for i in range(2))
        seq = [(d, byd[d][k]) for d in last3 if byd[d].get(k) is not None]
        if contiguous and len(seq) == 3 and seq[0][1] > seq[1][1] > seq[2][1]:
            cands.append({
                "rule": "B-连续下滑", "dim": k,
                "text": "%s连续三天下降：%d → %d → %d 分。"
                        % (label, round(seq[0][1]), round(seq[1][1]), round(seq[2][1]))
            })

    # 规则 C：入睡时间比基线晚 > 1.5 SD（仅陈述时间差）
    bt = (b.get("extra") or {}).get("bed_time_minutes")
    today_bed = clock_to_min((json_load(os.path.join(root, "daily", ref + ".json"), {})
                              .get("sleep") or {}).get("bed_time"))
    if bt and bt.get("sd") and today_bed is not None:
        z = (today_bed - bt["mean"]) / bt["sd"]
        if z > 1.5:
            diff_h = (today_bed - bt["mean"]) / 60.0
            cands.append({
                "rule": "C-入睡时间", "dim": "sleep_timing", "z": round(z, 2),
                "text": "今晚入睡时间 %s，比近 %d 天平均 %s 晚 %.1f 小时。"
                        % (min_to_clock(today_bed), bt.get("n", 0), bt.get("mean_clock"), diff_h)
            })

    # 频率上限：一周 1 次
    wk = _week_key(ref)
    already = [a for a in (b.get("alerts") or []) if a.get("week") == wk]
    if already:
        return {"alerts": [], "suppressed": cands, "cold_start": False,
                "reason": "本周（%s）已提醒过 1 次，本周不再提醒" % wk}

    if not cands:
        return {"alerts": [], "suppressed": [], "cold_start": False, "reason": "未触发任何偏差规则"}

    top = sorted(cands, key=lambda c: -abs(c.get("z") or 0))[:2]
    b.setdefault("alerts", []).append({
        "date": ref, "week": wk, "rules": [c["rule"] for c in top],
        "texts": [c["text"] for c in top], "at": _now()
    })
    json_save(os.path.join(root, "baseline.json"), b)
    return {"alerts": top, "suppressed": [], "cold_start": False, "reason": "触发 %d 条" % len(top)}


# ======================= 打分流水 =======================
SCORE_MAP = {"准": 1.0, "部分准": 0.5, "不准": 0.0, "准确": 1.0, "部分准确": 0.5}


def append_score(root, d, score, reason=""):
    path = os.path.join(root, "scores.jsonl")
    norm = SCORE_MAP.get((score or "").strip())
    if norm is None:
        raise ValueError("score 必须是 准 / 部分准 / 不准，收到：%r" % score)
    row = {"date": d, "score": (score or "").strip(), "reason": reason or "", "judged_at": _now()}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def read_scores(root):
    path = os.path.join(root, "scores.jsonl")
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


LAYER_KEYS = {"study": ["学习", "学", "时长", "效率", "科目", "题", "复习", "看书"],
              "body": ["睡", "身体", "累", "疲劳", "精力", "头痛", "胃", "症状"],
              "mood": ["情绪", "心情", "烦", "焦虑", "低落", "压力", "开心"]}


def infer_layer(reason):
    for layer, keys in LAYER_KEYS.items():
        if any(k in (reason or "") for k in keys):
            return layer
    return "unknown"


def check_three_miss(root):
    """连续 3 次不准 -> 必须发问并暂停该层推断"""
    rows = read_scores(root)
    tail = rows[-3:]
    if len(tail) < 3 or any(r.get("score") != "不准" for r in tail):
        return None
    layer = infer_layer(tail[-1].get("reason", ""))
    b = json_load(os.path.join(root, "baseline.json"), {}) or {}
    susp = b.get("suspended_layers") or []
    if layer != "unknown" and layer not in susp:
        susp.append(layer)
        b["suspended_layers"] = susp
        json_save(os.path.join(root, "baseline.json"), b)
    return {"layer": layer, "suspended": susp}


# ======================= 周复盘 =======================
def weekly_review(root, week=None):
    rows = read_scores(root)
    if not rows:
        return {"week": week, "hit_rate": None, "n": 0, "note": "本周还没有打分"}
    if week is None:
        week = _week_key(rows[-1]["date"])
    wk = [r for r in rows if _week_key(r["date"]) == week]
    if not wk:
        return {"week": week, "hit_rate": None, "n": 0, "note": "本周还没有打分"}
    vals = [SCORE_MAP.get(r["score"], 0.0) for r in wk]
    hit = statistics.fmean(vals)
    miss_layers = {}
    for r in wk:
        if r["score"] in ("不准", "部分准"):
            L = infer_layer(r.get("reason", ""))
            miss_layers[L] = miss_layers.get(L, 0) + 1
    worst = max(miss_layers, key=miss_layers.get) if miss_layers else None
    name = {"study": "学习维度", "body": "身体维度", "mood": "情绪维度", "unknown": "未标注层"}

    # 连续下滑/基线偏离的高发方向，用于给"下周调整"提供依据
    b = compute_baseline(root)
    advice = {
        "study": "下周把「学习」维度的推断改成只报时长与完成度，不再推断效率与投入程度。",
        "body": "下周把「身体」维度的推断改成只报睡眠时长与症状，不再推断疲劳程度。",
        "mood": "下周把「情绪」维度的推断改成只引用原话，不做情绪归因。",
        "unknown": "下周每条日记后附一句「依据是哪几个字段」，方便定位错在哪一层。",
        None: "本周命中率尚可，下周保持现有推断方式。",
    }[worst]

    note = "样本少于 3 条，命中率仅供参考" if len(wk) < 3 else ""
    return {
        "week": week, "n": len(wk), "hit_rate": round(hit, 3), "note": note,
        "counts": {s: sum(1 for r in wk if r["score"] == s) for s in ("准", "部分准", "不准")},
        "worst_layer": worst,
        "worst_layer_name": name.get(worst) if worst else None,
        "miss_by_layer": miss_layers,
        "adjust": advice,
        "cold_start": b.get("cold_start"),
        "suspended_layers": b.get("suspended_layers") or [],
    }


# ======================= index.md =======================
def render_index(root, days=14):
    recs = load_all_daily(root)
    b = compute_baseline(root)
    scores = {r["date"]: r for r in read_scores(root)}
    L = ["# 近期一览（最近 %d 天）" % days, ""]
    L.append("> 自动生成，仅在本对话内使用。原始数据在 `data/self/daily/`，不对外。")
    L.append("")
    if not recs:
        L += ["## 状态", "", "- 记录数：0", "- 冷启动：未开始（有第一条记录起算 14 天）", ""]
        L += ["## 最近记录", "", "（还没有记录。睡前说一段话就会出现在这里。）", ""]
        L += ["## 命中率", "", "（还没有打分。）", ""]
        with open(os.path.join(root, "index.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(L))
        return "\n".join(L)

    ref = max(r["date"] for r in recs)
    end = datetime.strptime(ref, "%Y-%m-%d")
    start = (end - timedelta(days=days - 1)).strftime("%Y-%m-%d")
    win = [r for r in recs if r["date"] >= start]

    L += ["## 状态", "",
          "- 最近记录日：%s" % ref,
          "- 累计记录：%d 天｜窗口内：%d 天" % (len(recs), len(win)),
          "- 基线：%s" % ("冷启动中，只记录不提醒（到 %s 为止）" % b.get("cold_start_until")
                         if b.get("cold_start")
                         else "%d 天滚动，已生效（冷启动已于 %s 结束）"
                              % (b.get("window_days", 14), b.get("cold_start_until"))),
          "- 本周提醒：%d 次" % len([a for a in (b.get("alerts") or [])
                                if a.get("week") == _week_key(ref)]),
          ""]

    L += ["## 最近记录", "",
          "| 日期 | 综合 | 学习 | 身体 | 情绪 | 自评 | 一句话 |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted(win, key=lambda x: x["date"], reverse=True):
        sc = score_record(r)
        j = scores.get(r["date"], {}).get("score", "—")
        one = (r.get("raw") or "").replace("\n", " ").strip()
        if len(one) > 28:
            one = one[:28] + "…"
        cell = lambda v: "—" if v is None else "%d" % round(v)  # noqa: E731
        L.append("| %s | %s | %s | %s | %s | %s | %s |"
                 % (r["date"], cell(sc["total"]), cell(sc["study"]),
                    cell(sc["body"]), cell(sc["mood"]), j, one or "—"))
    L.append("")

    L += ["## 14 天基线", ""]
    mets = b.get("metrics") or {}
    if not mets:
        L.append("（数据不足 2 天，暂不计算。）")
    else:
        L += ["| 维度 | 均值 | 标准差 | 样本 |", "| --- | --- | --- | --- |"]
        for k, label in (("study", "学习"), ("body", "身体"), ("mood", "情绪"), ("total", "综合")):
            m = mets.get(k) or {}
            L.append("| %s | %s | %s | %s |" % (
                label,
                "—" if m.get("mean") is None else "%.1f" % m["mean"],
                "—" if m.get("sd") is None else "%.1f" % m["sd"],
                m.get("n", 0)))
    L.append("")

    rows = read_scores(root)
    L += ["## 命中率", ""]
    if not rows:
        L.append("（还没有打分。）")
    else:
        wk = _week_key(ref)
        wr = weekly_review(root, wk)
        L.append("- 本周（%s）：%s（n=%d）%s" % (wk, "—" if wr["hit_rate"] is None
                                           else "%.0f%%" % (wr["hit_rate"] * 100), wr["n"],
                                           "　样本少于 3 条，仅供参考" if wr["n"] < 3 else ""))
        allv = [SCORE_MAP.get(r["score"], 0) for r in rows]
        L.append("- 累计：%.0f%%（n=%d）" % (statistics.fmean(allv) * 100, len(allv)))
        if wr.get("worst_layer_name"):
            L.append("- 最常出错：%s" % wr["worst_layer_name"])
    if b.get("suspended_layers"):
        L.append("- 已暂停推断的层：%s" % "、".join(b["suspended_layers"]))
    L.append("")

    L += ["## 提醒记录", ""]
    al = b.get("alerts") or []
    if not al:
        L.append("（无）")
    else:
        for a in al[-5:]:
            L.append("- %s：%s" % (a.get("date"), "；".join(a.get("texts") or [])))
    L.append("")

    with open(os.path.join(root, "index.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return "\n".join(L)


# ======================= 命令 =======================
def _now():
    """本地时间 ISO8601，带 +08:00 形式的时区"""
    dt = datetime.now().astimezone()
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + dt.strftime("%z")[:3] + ":" + dt.strftime("%z")[3:]


EMPTY_DAILY = {
    "date": None, "raw": "",
    "sleep": {"bed_time": None, "wake_time": None, "hours": None, "quality": None},
    "body": {"fatigue": None, "symptoms": [], "energy": None},
    "study": {"subjects": [], "hours": None, "completion": None, "efficiency": None},
    "mood": {"level": None, "events": []},
    "missing": [], "diary": "", "score": None,
}


def cmd_new(root, d, payload=None, raw=None):
    path = os.path.join(root, "daily", d + ".json")
    rec = json_load(path, None)
    if rec is None:
        rec = json.loads(json.dumps(EMPTY_DAILY))
        rec["date"] = d
    if raw:
        rec["raw"] = (rec["raw"] + "\n" + raw).strip() if rec.get("raw") else raw
    if payload:
        for k in ("sleep", "body", "study", "mood"):
            if k in payload and isinstance(payload[k], dict):
                for kk, vv in payload[k].items():
                    if vv not in (None, "", []) or rec[k].get(kk) in (None, "", []):
                        rec[k][kk] = vv
        if payload.get("raw"):
            rec["raw"] = (rec["raw"] + "\n" + payload["raw"]).strip() if rec.get("raw") else payload["raw"]
    rec["missing"] = compute_missing(rec)
    sc = score_record(rec)
    rec["score"] = sc["total"]
    b = compute_baseline(root)
    cold = bool(b.get("cold_start"))
    rec["diary"] = build_diary(rec, sc, b, cold)
    json_save(path, rec)
    compute_baseline(root)
    render_index(root)
    return rec, sc, cold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("SELF_TRACK_ROOT", DEFAULT_ROOT))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("new"); p.add_argument("--date", required=True)
    p.add_argument("--json"); p.add_argument("--raw"); p.add_argument("--print", action="store_true")

    p = sub.add_parser("judge"); p.add_argument("--date", required=True)
    p.add_argument("--score", required=True); p.add_argument("--reason", default="")

    sub.add_parser("baseline")
    p = sub.add_parser("check"); p.add_argument("--date"); p.add_argument("--force", action="store_true")
    p = sub.add_parser("weekly"); p.add_argument("--week")
    sub.add_parser("index")
    p = sub.add_parser("show"); p.add_argument("--date", required=True)

    a = ap.parse_args()
    root = a.root

    if a.cmd == "new":
        payload = None
        if a.json:
            payload = json_load(a.json, None) if os.path.exists(a.json) else json.loads(a.json)
        rec, sc, cold = cmd_new(root, a.date, payload, a.raw)
        if a.print:
            print(rec["diary"])
        else:
            print(json.dumps({"date": rec["date"], "score": sc, "cold_start": cold,
                              "missing": rec["missing"]}, ensure_ascii=False, indent=2))
    elif a.cmd == "judge":
        row = append_score(root, a.date, a.score, a.reason)
        print(json.dumps(row, ensure_ascii=False))
        t = check_three_miss(root)
        if t:
            print("\n[连续 3 次「不准」] 是我哪一层理解错了？（学习 / 身体 / 情绪）")
            print("已暂停该层推断：%s" % (t["suspended"] or "待确认"))
        render_index(root)
    elif a.cmd == "baseline":
        print(json.dumps(compute_baseline(root), ensure_ascii=False, indent=2))
    elif a.cmd == "check":
        r = detect_deviation(root, a.date, a.force)
        print(json.dumps(r, ensure_ascii=False, indent=2))
    elif a.cmd == "weekly":
        print(json.dumps(weekly_review(root, a.week), ensure_ascii=False, indent=2))
    elif a.cmd == "index":
        print(render_index(root))
    elif a.cmd == "show":
        rec = json_load(os.path.join(root, "daily", a.date + ".json"), None)
        if not rec:
            print("没有 %s 的记录" % a.date); sys.exit(1)
        print(rec["diary"])


if __name__ == "__main__":
    main()
