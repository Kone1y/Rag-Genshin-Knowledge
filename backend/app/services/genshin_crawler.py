import httpx
import logging

logger = logging.getLogger(__name__)

BASE_URL = "https://genshin.jmp.blue"

CN_NAMES = {
    "albedo": "阿贝多", "aloy": "埃洛伊", "amber": "安柏", "arlecchino": "阿蕾奇诺",
    "ayaka": "神里绫华", "ayato": "神里绫人", "baizhu": "白术", "bennett": "班尼特",
    "candace": "坎蒂丝", "charlotte": "夏洛蒂", "chevreuse": "夏沃蕾", "childe": "达达利亚",
    "chiori": "千织", "collei": "柯莱", "cyno": "赛诺", "dehya": "迪希雅",
    "diluc": "迪卢克", "diona": "迪奥娜", "dori": "多莉", "eitri": "艾特里",
    "emilie": "艾梅莉埃", "eula": "优菈", "faruzan": "珐露珊", "fischl": "菲谢尔",
    "freminet": "菲米尼", "furina": "芙宁娜", "gaming": "嘉明", "ganyu": "甘雨",
    "gauming": "嘉明", "gorou": "五郎", "heizou": "鹿野院平藏", "hu-tao": "胡桃",
    "ichika": "千织", "il-dottore": "博士", "jean": "琴", "kaedehara-kazuha": "枫原万叶",
    "kaeya": "凯亚", "kaveh": "卡维", "kazuha": "枫原万叶", "keqing": "刻晴",
    "kinich": "基尼奇", "kirara": "绮良良", "klee": "可莉", "kujou-sara": "九条裟罗",
    "kuki-shinobu": "久岐忍", "layla": "莱依拉", "lisa": "丽莎", "lyney": "林尼",
    "lynette": "琳妮特", "mika": "米卡", "mona": "莫娜", "nahida": "纳西妲",
    "navia": "娜维娅", "neuvillette": "那维莱特", "nilou": "妮露", "ninguang": "凝光",
    "noelle": "诺艾尔", "ororon": "欧洛伦", "qiqi": "七七", "raiden-shogun": "雷电将军",
    "razor": "雷泽", "rosaria": "罗莎莉亚", "sangonomiya-kokomi": "珊瑚宫心海",
    "sayu": "早柚", "sethos": "赛索斯", "shenhe": "申鹤", "shikanoin-heizou": "鹿野院平藏",
    "sigewinne": "希格雯", "sucrose": "砂糖", "tartaglia": "达达利亚",
    "thoma": "托马", "tighnari": "提纳里", "traveler-anemo": "旅行者(风)",
    "traveler-dendro": "旅行者(草)", "traveler-electro": "旅行者(雷)",
    "traveler-geo": "旅行者(岩)", "traveler-hydro": "旅行者(水)",
    "traveler-pyro": "旅行者(火)", "venti": "温迪", "vidor": "维多尔",
    "wanderer": "流浪者", "wriothesley": "莱欧斯利", "xiangling": "香菱",
    "xianyun": "闲云", "xiao": "魈", "xingqiu": "行秋", "xinyan": "辛焱",
    "yae-miko": "八重神子", "yanfei": "烟绯", "yaoyao": "瑶瑶",
    "yelan": "夜兰", "yoimiya": "宵宫", "yoon-jin": "韵锦",
    "yun-jin": "云堇", "zhongli": "钟离",
}

VISION_CN = {
    "Pyro": "火", "Hydro": "水", "Anemo": "风", "Electro": "雷",
    "Cryo": "冰", "Geo": "岩", "Dendro": "草",
}

WEAPON_CN = {
    "Sword": "单手剑", "Claymore": "双手剑", "Polearm": "长柄武器",
    "Bow": "弓", "Catalyst": "法器",
}

NATION_CN = {
    "Mondstadt": "蒙德", "Liyue": "璃月", "Inazuma": "稻妻",
    "Sumeru": "须弥", "Fontaine": "枫丹", "Natlan": "纳塔",
    "Snezhnaya": "至冬", "Khaenri'ah": "坎瑞亚",
}


def _cn(key: str, mapping: dict[str, str]) -> str:
    return mapping.get(key, key)


def _format_character(char: dict) -> str:
    cid = char["id"]
    cn_name = _cn(cid, CN_NAMES)
    lines = [
        f"角色: {cn_name} ({char['name']})",
        f"称号: {char.get('title', '无')}",
        f"神之眼: {_cn(char.get('vision', ''), VISION_CN)} ({char.get('vision', '')})",
        f"武器: {_cn(char.get('weapon', ''), WEAPON_CN)} ({char.get('weapon', '')})",
        f"稀有度: {'★' * char.get('rarity', 0)}",
        f"性别: {char.get('gender', '未知')}",
        f"所属: {_cn(char.get('nation', ''), NATION_CN)} ({char.get('nation', '')})",
        f" affiliation: {char.get('affiliation', '无')}",
        f"命之座: {char.get('constellation', '无')}",
        f"生日: {char.get('birthday', '未知')}",
        f"描述: {char.get('description', '无')}",
    ]

    for talent in char.get("skillTalents", []):
        lines.append(f"\n技能: {talent['name']} ({talent.get('unlock', '')})")
        lines.append(f"  {talent.get('description', '')}")
        for u in talent.get("upgrades", []):
            lines.append(f"  - {u['name']}: {u['value']}")

    for talent in char.get("passiveTalents", []):
        lines.append(f"\n被动天赋: {talent['name']} ({talent.get('unlock', '')})")
        lines.append(f"  {talent.get('description', '')}")

    for c in char.get("constellations", []):
        lines.append(f"\n命座 {c['level']}: {c['name']} ({c.get('unlock', '')})")
        lines.append(f"  {c.get('description', '')}")

    ascension = char.get("ascension_materials", {})
    if ascension:
        lines.append("\n突破材料:")
        for level, materials in ascension.items():
            material_str = ", ".join(f"{m['name']} x{m['value']}" for m in materials)
            lines.append(f"  {level}: {material_str}")

    return "\n".join(lines)


def _format_weapon(weapon: dict) -> str:
    lines = [
        f"武器: {weapon['name']}",
        f"类型: {_cn(weapon.get('type', ''), WEAPON_CN)} ({weapon.get('type', '')})",
        f"稀有度: {'★' * weapon.get('rarity', 0)}",
        f"基础攻击力: {weapon.get('baseAttack', 0)}",
        f"副属性: {weapon.get('subStat', '无')}",
        f"被动效果: {weapon.get('passiveName', '无')}",
        f"  {weapon.get('passiveDesc', '无')}",
        f"获取途径: {weapon.get('location', '未知')}",
    ]
    return "\n".join(lines)


def _format_artifact(artifact: dict) -> str:
    lines = [
        f"圣遗物: {artifact['name']}",
        f"最高稀有度: {'★' * artifact.get('max_rarity', 0)}",
    ]
    if artifact.get("2-piece_bonus"):
        lines.append(f"2件套效果: {artifact['2-piece_bonus']}")
    if artifact.get("4-piece_bonus"):
        lines.append(f"4件套效果: {artifact['4-piece_bonus']}")
    return "\n".join(lines)


async def crawl_all() -> list[dict[str, str]]:
    """Crawl characters, weapons, and artifacts from genshin.jmp.blue.
    Returns list of {"text": ..., "metadata": ...} dicts ready for embedding."""
    results = []
    categories = [
        ("characters", "角色", _format_character),
        ("weapons", "武器", _format_weapon),
        ("artifacts", "圣遗物", _format_artifact),
    ]

    async with httpx.AsyncClient(timeout=30) as client:
        for endpoint, category_cn, formatter in categories:
            try:
                resp = await client.get(f"{BASE_URL}/{endpoint}")
                resp.raise_for_status()
                ids = resp.json()
                logger.info(f"Found {len(ids)} {endpoint}")

                for item_id in ids:
                    try:
                        detail_resp = await client.get(f"{BASE_URL}/{endpoint}/{item_id}")
                        if detail_resp.status_code != 200:
                            continue
                        data = detail_resp.json()
                        text = formatter(data)
                        results.append({
                            "text": text,
                            "metadata": {
                                "doc_id": f"genshin-{endpoint}",
                                "category": category_cn,
                                "source_id": item_id,
                                "name": data.get("name", item_id),
                            },
                        })
                    except Exception as e:
                        logger.warning(f"Failed to fetch {endpoint}/{item_id}: {e}")
                        continue
            except Exception as e:
                logger.error(f"Failed to fetch {endpoint} list: {e}")
                continue

    logger.info(f"Crawled {len(results)} items total")
    return results
