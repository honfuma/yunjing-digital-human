# -*- coding: utf-8 -*-
"""Persistent user data (v1.5.0): script library, danmaku rules, voice
profiles, lip-sync settings, products and the speech queue.

Everything lives as plain JSON under ``runtime/`` so users can back it up or
delete it to reset.  Writes are atomic (tmp file + os.replace).
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid

from . import assets
from .lipsync import clamp_settings

SCRIPT_CATEGORIES = ["开场", "产品", "促单", "答疑", "结尾", "自定义"]

DEFAULT_SCRIPTS = [
    {"title": "开场欢迎", "category": "开场",
     "text": "大家好，欢迎来到直播间！今天给大家准备了工厂直供的好物和专属福利，先点个关注，马上开始讲解。"},
    {"title": "产品介绍", "category": "产品", "product_id": "seed-product-1",
     "text": "这款产品是我们工厂的热销款，用料扎实、做工精细，支持定制尺寸和颜色，品质看得见，交期有保障。"},
    {"title": "限时促单", "category": "促单",
     "text": "直播间专属价只在今天，库存不多，想要的朋友抓紧拍下，拍完记得在评论区留言，我们优先安排发货。"},
    {"title": "价格答疑", "category": "答疑",
     "text": "价格已经是工厂直供价了，量大还有团购优惠。把您的需求发在评论区，我马上给您核算专属报价。"},
    {"title": "售后保障", "category": "答疑",
     "text": "大家放心下单，我们提供完善的售后保障，有任何问题随时联系客服，都会第一时间为您处理。"},
    {"title": "结尾感谢", "category": "结尾",
     "text": "感谢大家今天的陪伴和支持，没拍到的朋友点个关注，我们下一场直播再见！"},
]

DEFAULT_RULES = [
    {"keyword": "多少钱", "reply": "价格是工厂直供价，量大还有优惠，把需求发在评论区，我马上给您核算专属报价。", "enabled": True},
    {"keyword": "价格", "reply": "直播间是专属优惠价，具体报价看规格和数量，留言告诉我您的需求即可。", "enabled": True},
    {"keyword": "优惠", "reply": "今天下单有直播间专属优惠，库存有限，抓紧拍下哦。", "enabled": True},
    {"keyword": "发货", "reply": "现货款会尽快安排发货，定制款按约定交期生产，发货后客服会同步物流信息。", "enabled": True},
    {"keyword": "售后", "reply": "我们提供完善的售后保障，有问题随时联系客服，都会第一时间处理。", "enabled": True},
]

# Curated Edge neural voices offered in the UI; any other edge-tts voice id
# can be typed in manually in a custom profile.
EDGE_VOICE_CATALOG = [
    {"edge": "zh-CN-XiaoxiaoNeural", "label": "晓晓 · 女声（自然亲和）", "gender": "female"},
    {"edge": "zh-CN-XiaoyiNeural", "label": "晓伊 · 女声（清亮活泼）", "gender": "female"},
    {"edge": "zh-CN-XiaohanNeural", "label": "晓涵 · 女声（温柔）", "gender": "female"},
    {"edge": "zh-CN-XiaomengNeural", "label": "晓梦 · 女声（甜美）", "gender": "female"},
    {"edge": "zh-CN-XiaomoNeural", "label": "晓墨 · 女声（知性）", "gender": "female"},
    {"edge": "zh-CN-XiaoqiuNeural", "label": "晓秋 · 女声（成熟）", "gender": "female"},
    {"edge": "zh-CN-XiaoruiNeural", "label": "晓睿 · 女声（干练）", "gender": "female"},
    {"edge": "zh-CN-XiaoshuangNeural", "label": "晓双 · 女声（清新）", "gender": "female"},
    {"edge": "zh-CN-XiaoyanNeural", "label": "晓颜 · 女声（专业）", "gender": "female"},
    {"edge": "zh-CN-XiaoyouNeural", "label": "晓悠 · 女声（轻柔）", "gender": "female"},
    {"edge": "zh-CN-XiaozhenNeural", "label": "晓甄 · 女声（沉稳）", "gender": "female"},
    {"edge": "zh-CN-YunxiNeural", "label": "云希 · 男声（年轻自然）", "gender": "male"},
    {"edge": "zh-CN-YunyangNeural", "label": "云扬 · 男声（专业播报）", "gender": "male"},
    {"edge": "zh-CN-YunjianNeural", "label": "云健 · 男声（浑厚）", "gender": "male"},
    {"edge": "zh-CN-YunxiaNeural", "label": "云夏 · 男声（少年感）", "gender": "male"},
    {"edge": "zh-CN-YunfengNeural", "label": "云枫 · 男声（沉稳）", "gender": "male"},
    {"edge": "zh-CN-YunhaoNeural", "label": "云皓 · 男声（磁性）", "gender": "male"},
    {"edge": "zh-CN-YunzeNeural", "label": "云泽 · 男声（温和）", "gender": "male"},
]

DEFAULT_VOICES = [
    {"name": "晓晓 · 女声（自然亲和）", "edge_voice": "zh-CN-XiaoxiaoNeural", "rate": 8, "pitch": 0,
     "volume": 100, "avatar_id": "zhixia", "builtin": True},
    {"name": "晓伊 · 女声（清亮活泼）", "edge_voice": "zh-CN-XiaoyiNeural", "rate": 10, "pitch": 2,
     "volume": 100, "avatar_id": "xiaodi", "builtin": True},
    {"name": "云希 · 男声（年轻自然）", "edge_voice": "zh-CN-YunxiNeural", "rate": 8, "pitch": 0,
     "volume": 100, "avatar_id": "qiming", "builtin": True},
    {"name": "云扬 · 男声（专业播报）", "edge_voice": "zh-CN-YunyangNeural", "rate": 4, "pitch": -2,
     "volume": 100, "avatar_id": None, "builtin": True},
]


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


class JsonStore:
    """One JSON document with a lock and atomic saves."""

    def __init__(self, filename: str, default_factory):
        self.path = os.path.join(assets.RUNTIME, filename)
        self.lock = threading.RLock()
        self._default_factory = default_factory
        self.data = self._load()

    def _load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        data = self._default_factory()
        self.data = data
        self.save()
        return data

    def save(self):
        try:
            os.makedirs(assets.RUNTIME, exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
        except Exception as e:
            print(f"[store] save {self.path} failed:", e)


def _seed_scripts():
    return {"scripts": [dict(s, id=_new_id(), created=_now(), updated=_now()) for s in DEFAULT_SCRIPTS]}


def _seed_rules():
    return {"rules": [dict(r, id=_new_id()) for r in DEFAULT_RULES],
            "settings": {"reply_policy": "queue", "cooldown_sec": 8}}


def _seed_voices():
    voices = [dict(v, id=_new_id()) for v in DEFAULT_VOICES]
    return {"voices": voices, "default_voice_id": voices[0]["id"]}


def _seed_lipsync():
    return {"settings": clamp_settings(None), "calibration": None}


DEFAULT_PRODUCTS = [
    {"id": "seed-product-1", "name": "人体工学办公椅", "price": "直播价 ¥599",
     "points": "透气网布,腰托可调,现货速发", "subtitle": "工厂直供 · 支持定制",
     "on_sale": True},
    {"id": "seed-product-2", "name": "升降办公桌", "price": "直播价 ¥899",
     "points": "电动升降,静音电机,整桌发货", "subtitle": "工厂直供 · 工程配套",
     "on_sale": True},
]


def _seed_products():
    return {"products": [dict(p) for p in DEFAULT_PRODUCTS],
            "current_product_id": DEFAULT_PRODUCTS[0]["id"],
            # finish_current: 播完当前句再切换 | interrupt: 立即中断不匹配话术
            "settings": {"switch_policy": "finish_current"}}


NEURAL_MODES = ("auto", "neural", "sprite")
NEURAL_MIRRORS = ("hf-mirror", "huggingface")
DEFAULT_NEURAL_SETTINGS = {"mode": "auto", "batch_size": 8,
                           "start_buffer_frames": 12, "mirror": "hf-mirror"}


def clamp_neural_settings(patch=None, base=None):
    out = dict(DEFAULT_NEURAL_SETTINGS)
    for src in (base, patch):
        if not isinstance(src, dict):
            continue
        if src.get("mode") in NEURAL_MODES:
            out["mode"] = src["mode"]
        if src.get("mirror") in NEURAL_MIRRORS:
            out["mirror"] = src["mirror"]
        for key, lo, hi in (("batch_size", 1, 32), ("start_buffer_frames", 0, 75)):
            if key in src and src[key] is not None:
                try:
                    out[key] = max(lo, min(hi, int(round(float(src[key])))))
                except (TypeError, ValueError):
                    pass
    return out


def _seed_neural():
    return {"settings": dict(DEFAULT_NEURAL_SETTINGS), "test": None}


def _seed_queue():
    return {"items": [], "held": [], "loop": False, "paused": False}


class UserStore:
    def __init__(self):
        self.scripts = JsonStore("scripts.json", _seed_scripts)
        self.rules = JsonStore("danmaku_rules.json", _seed_rules)
        self.voices = JsonStore("voices.json", _seed_voices)
        self.lipsync = JsonStore("lipsync.json", _seed_lipsync)
        self.products = JsonStore("products.json", _seed_products)
        self.queue = JsonStore("queue.json", _seed_queue)
        self.neural = JsonStore("neural.json", _seed_neural)

    # -------------------------------------------------------------- scripts
    def list_scripts(self) -> list[dict]:
        with self.scripts.lock:
            return [dict(s) for s in self.scripts.data.get("scripts", [])]

    def upsert_script(self, payload: dict) -> dict:
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError("话术内容不能为空")
        category = str(payload.get("category", "自定义"))
        if category not in SCRIPT_CATEGORIES:
            category = "自定义"
        title = str(payload.get("title", "")).strip()[:40] or text[:16]
        product_id = payload.get("product_id") or None
        product_id = str(product_id)[:40] if product_id else None
        with self.scripts.lock:
            items = self.scripts.data.setdefault("scripts", [])
            sid = str(payload.get("id", "") or "")
            for s in items:
                if sid and s.get("id") == sid:
                    s.update({"title": title, "category": category, "text": text[:1000],
                              "product_id": product_id, "updated": _now()})
                    self.scripts.save()
                    return dict(s)
            item = {"id": _new_id(), "title": title, "category": category,
                    "text": text[:1000], "product_id": product_id,
                    "created": _now(), "updated": _now()}
            items.append(item)
            self.scripts.save()
            return dict(item)

    def delete_script(self, sid: str) -> bool:
        with self.scripts.lock:
            items = self.scripts.data.get("scripts", [])
            kept = [s for s in items if s.get("id") != sid]
            if len(kept) == len(items):
                return False
            self.scripts.data["scripts"] = kept
            self.scripts.save()
            return True

    # -------------------------------------------------------------- danmaku rules
    def list_rules(self) -> dict:
        with self.rules.lock:
            return {"rules": [dict(r) for r in self.rules.data.get("rules", [])],
                    "settings": dict(self.rules.data.get("settings", {}))}

    def upsert_rule(self, payload: dict) -> dict:
        keyword = str(payload.get("keyword", "")).strip()
        reply = str(payload.get("reply", "")).strip()
        if not keyword or not reply:
            raise ValueError("关键词和回复话术都不能为空")
        with self.rules.lock:
            items = self.rules.data.setdefault("rules", [])
            rid = str(payload.get("id", "") or "")
            for r in items:
                if rid and r.get("id") == rid:
                    r.update({"keyword": keyword[:40], "reply": reply[:500],
                              "product_id": (str(payload["product_id"])[:40]
                                             if payload.get("product_id") else None),
                              "enabled": bool(payload.get("enabled", True))})
                    self.rules.save()
                    return dict(r)
            item = {"id": _new_id(), "keyword": keyword[:40], "reply": reply[:500],
                    "product_id": (str(payload["product_id"])[:40]
                                   if payload.get("product_id") else None),
                    "enabled": bool(payload.get("enabled", True))}
            items.append(item)
            self.rules.save()
            return dict(item)

    def delete_rule(self, rid: str) -> bool:
        with self.rules.lock:
            items = self.rules.data.get("rules", [])
            kept = [r for r in items if r.get("id") != rid]
            if len(kept) == len(items):
                return False
            self.rules.data["rules"] = kept
            self.rules.save()
            return True

    def set_rule_settings(self, patch: dict) -> dict:
        with self.rules.lock:
            st = self.rules.data.setdefault("settings", {})
            if patch.get("reply_policy") in ("queue", "interrupt"):
                st["reply_policy"] = patch["reply_policy"]
            if "cooldown_sec" in patch:
                try:
                    st["cooldown_sec"] = max(0, min(120, int(patch["cooldown_sec"])))
                except Exception:
                    pass
            self.rules.save()
            return dict(st)

    def match_rule(self, text: str) -> dict | None:
        """First enabled rule whose keyword appears in *text* (longest keyword wins)."""
        t = (text or "").strip()
        if not t:
            return None
        with self.rules.lock:
            rules = [dict(r) for r in self.rules.data.get("rules", []) if r.get("enabled", True)]
        hits = [r for r in rules if r.get("keyword") and r["keyword"] in t]
        if not hits:
            return None
        hits.sort(key=lambda r: len(r["keyword"]), reverse=True)
        return hits[0]

    # -------------------------------------------------------------- voices
    def list_voices(self) -> dict:
        with self.voices.lock:
            return {"voices": [dict(v) for v in self.voices.data.get("voices", [])],
                    "default_voice_id": self.voices.data.get("default_voice_id"),
                    "catalog": EDGE_VOICE_CATALOG}

    @staticmethod
    def _clean_voice(payload: dict, base: dict | None = None) -> dict:
        v = dict(base or {})
        name = str(payload.get("name", v.get("name", ""))).strip()
        edge = str(payload.get("edge_voice", v.get("edge_voice", ""))).strip()
        if not name:
            raise ValueError("声音档案名称不能为空")
        if not edge:
            raise ValueError("请选择音色或填写 edge-tts voice id")
        def _int(key, default, lo, hi):
            try:
                return max(lo, min(hi, int(round(float(payload.get(key, v.get(key, default)))))))
            except Exception:
                return default
        avatar = payload.get("avatar_id", v.get("avatar_id"))
        v.update({
            "name": name[:40],
            "edge_voice": edge[:80],
            "rate": _int("rate", 8, -30, 40),
            "pitch": _int("pitch", 0, -25, 25),
            "volume": _int("volume", 100, 0, 150),
            "avatar_id": str(avatar) if avatar else None,
        })
        return v

    def upsert_voice(self, payload: dict) -> dict:
        with self.voices.lock:
            items = self.voices.data.setdefault("voices", [])
            vid = str(payload.get("id", "") or "")
            result = None
            for v in items:
                if vid and v.get("id") == vid:
                    v.update(self._clean_voice(payload, v))
                    result = v
                    break
            if result is None:
                result = self._clean_voice(payload)
                result["id"] = _new_id()
                result["builtin"] = False
                items.append(result)
            # one avatar binds to at most one voice profile
            if result.get("avatar_id"):
                for v in items:
                    if v is not result and v.get("avatar_id") == result["avatar_id"]:
                        v["avatar_id"] = None
            self.voices.save()
            return dict(result)

    def delete_voice(self, vid: str) -> bool:
        with self.voices.lock:
            items = self.voices.data.get("voices", [])
            if len(items) <= 1:
                raise ValueError("至少保留一个声音档案")
            kept = [v for v in items if v.get("id") != vid]
            if len(kept) == len(items):
                return False
            self.voices.data["voices"] = kept
            if self.voices.data.get("default_voice_id") == vid:
                self.voices.data["default_voice_id"] = kept[0]["id"]
            self.voices.save()
            return True

    def set_default_voice(self, vid: str) -> dict:
        with self.voices.lock:
            items = self.voices.data.get("voices", [])
            found = next((v for v in items if v.get("id") == vid), None)
            if found is None:
                raise ValueError("声音档案不存在")
            self.voices.data["default_voice_id"] = vid
            self.voices.save()
            return dict(found)

    def get_voice(self, vid: str | None) -> dict | None:
        with self.voices.lock:
            items = self.voices.data.get("voices", [])
            if vid:
                found = next((dict(v) for v in items if v.get("id") == vid), None)
                if found:
                    return found
            default_id = self.voices.data.get("default_voice_id")
            found = next((dict(v) for v in items if v.get("id") == default_id), None)
            return found or (dict(items[0]) if items else None)

    def voice_for_avatar(self, avatar_id: str) -> dict | None:
        with self.voices.lock:
            for v in self.voices.data.get("voices", []):
                if v.get("avatar_id") and v["avatar_id"] == avatar_id:
                    return dict(v)
        return None

    # -------------------------------------------------------------- lip-sync
    def get_lipsync(self) -> dict:
        with self.lipsync.lock:
            return {"settings": clamp_settings(self.lipsync.data.get("settings")),
                    "calibration": self.lipsync.data.get("calibration")}

    def set_lipsync(self, patch: dict) -> dict:
        with self.lipsync.lock:
            current = clamp_settings(self.lipsync.data.get("settings"))
            merged = clamp_settings(patch, base=current)
            self.lipsync.data["settings"] = merged
            self.lipsync.save()
            return merged

    def set_calibration(self, record: dict | None):
        with self.lipsync.lock:
            self.lipsync.data["calibration"] = record
            self.lipsync.save()

    # -------------------------------------------------------------- products (v1.5.0)
    def list_products(self) -> dict:
        with self.products.lock:
            return {"products": [dict(p) for p in self.products.data.get("products", [])],
                    "current_product_id": self.products.data.get("current_product_id"),
                    "settings": dict(self.products.data.get("settings", {}))}

    def current_product(self) -> dict | None:
        with self.products.lock:
            cid = self.products.data.get("current_product_id")
            for p in self.products.data.get("products", []):
                if p.get("id") == cid:
                    return dict(p)
            return None

    def product_names(self) -> dict:
        with self.products.lock:
            return {str(p["id"]): p.get("name", "") for p in self.products.data.get("products", [])}

    def upsert_product(self, payload: dict) -> dict:
        name = str(payload.get("name", "")).strip()
        if not name:
            raise ValueError("产品名称不能为空")
        fields = {"name": name[:40],
                  "price": str(payload.get("price", "")).strip()[:40],
                  "points": str(payload.get("points", "")).strip()[:80],
                  "subtitle": str(payload.get("subtitle", "")).strip()[:60],
                  "on_sale": bool(payload.get("on_sale", True))}
        with self.products.lock:
            items = self.products.data.setdefault("products", [])
            pid = str(payload.get("id", "") or "")
            for p in items:
                if pid and p.get("id") == pid:
                    p.update(fields)
                    self.products.save()
                    return dict(p)
            item = {"id": _new_id(), **fields}
            items.append(item)
            if not self.products.data.get("current_product_id"):
                self.products.data["current_product_id"] = item["id"]
            self.products.save()
            return dict(item)

    def delete_product(self, pid: str) -> bool:
        with self.products.lock:
            items = self.products.data.get("products", [])
            kept = [p for p in items if p.get("id") != pid]
            if len(kept) == len(items):
                return False
            self.products.data["products"] = kept
            if self.products.data.get("current_product_id") == pid:
                nxt = next((p for p in kept if p.get("on_sale", True)), kept[0] if kept else None)
                self.products.data["current_product_id"] = nxt["id"] if nxt else None
            self.products.save()
            return True

    def set_current_product(self, pid: str | None) -> dict | None:
        with self.products.lock:
            if pid:
                found = next((p for p in self.products.data.get("products", [])
                              if p.get("id") == pid), None)
                if found is None:
                    raise ValueError("产品不存在")
                if not found.get("on_sale", True):
                    raise ValueError("该产品已下架，请先上架再设为在播")
                self.products.data["current_product_id"] = pid
            else:
                self.products.data["current_product_id"] = None
            self.products.save()
        return self.current_product()

    def set_product_settings(self, patch: dict) -> dict:
        with self.products.lock:
            st = self.products.data.setdefault("settings", {})
            if patch.get("switch_policy") in ("finish_current", "interrupt"):
                st["switch_policy"] = patch["switch_policy"]
            self.products.save()
            return dict(st)

    # -------------------------------------------------------------- neural engine (v1.7.0)
    def get_neural_settings(self) -> dict:
        with self.neural.lock:
            return clamp_neural_settings(self.neural.data.get("settings"))

    def set_neural_settings(self, patch: dict) -> dict:
        with self.neural.lock:
            merged = clamp_neural_settings(patch, base=self.neural.data.get("settings"))
            self.neural.data["settings"] = merged
            self.neural.save()
            return dict(merged)

    def get_neural_test(self):
        with self.neural.lock:
            t = self.neural.data.get("test")
            return dict(t) if isinstance(t, dict) else None

    def set_neural_test(self, record):
        with self.neural.lock:
            self.neural.data["test"] = dict(record) if isinstance(record, dict) else None
            self.neural.save()

    # -------------------------------------------------------------- speech queue (v1.5.0)
    def load_queue(self) -> dict:
        with self.queue.lock:
            return {"items": [dict(i) for i in self.queue.data.get("items", [])],
                    "held": [dict(i) for i in self.queue.data.get("held", [])],
                    "loop": bool(self.queue.data.get("loop", False)),
                    "paused": bool(self.queue.data.get("paused", False))}

    def save_queue(self, items: list, held: list, loop: bool, paused: bool):
        with self.queue.lock:
            self.queue.data = {"items": [dict(i) for i in items],
                               "held": [dict(i) for i in held],
                               "loop": bool(loop), "paused": bool(paused)}
            self.queue.save()
