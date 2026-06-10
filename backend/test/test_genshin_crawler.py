import pytest
from app.services.genshin_crawler import (
    _format_character,
    _format_weapon,
    _format_artifact,
    _cn,
    CN_NAMES,
    VISION_CN,
    WEAPON_CN,
)


class TestGenshinCrawlerFormatting:
    def test_format_character_basic(self):
        char = {
            "id": "hu-tao", "name": "Hu Tao", "title": "Fragrance in Thaw",
            "vision": "Pyro", "weapon": "Polearm", "gender": "Female",
            "nation": "Liyue", "affiliation": "Wangsheng Funeral Parlor",
            "rarity": 5, "constellation": "Papilio Charontis",
            "birthday": "0000-07-15",
            "description": "The 77th Director of the Wangsheng Funeral Parlor.",
            "skillTalents": [], "passiveTalents": [], "constellations": [],
        }
        text = _format_character(char)
        assert "胡桃" in text
        assert "Hu Tao" in text
        assert "火" in text
        assert "长柄武器" in text
        assert "★★★★★" in text
        assert "璃月" in text
        assert "Wangsheng Funeral Parlor" in text

    def test_format_character_with_skills(self):
        char = {
            "id": "test", "name": "TestChar", "title": "Test Title",
            "vision": "Electro", "weapon": "Sword", "gender": "Male",
            "nation": "Mondstadt", "affiliation": "Test", "rarity": 4,
            "constellation": "Test Const", "birthday": "0000-01-01",
            "description": "Test description.",
            "skillTalents": [
                {
                    "name": "Test Skill", "unlock": "Elemental Skill",
                    "description": "Does damage.", "type": "ELEMENTAL_SKILL",
                    "upgrades": [{"name": "DMG", "value": "100%"}],
                }
            ],
            "passiveTalents": [
                {"name": "Passive1", "unlock": "Unlocked at Ascension 1", "description": "Does passive stuff."}
            ],
            "constellations": [
                {"name": "C1", "unlock": "Constellation Lv. 1", "description": "C1 effect.", "level": 1}
            ],
        }
        text = _format_character(char)
        assert "Test Skill" in text
        assert "Elemental Skill" in text
        assert "DMG: 100%" in text
        assert "Passive1" in text
        assert "命座 1: C1" in text

    def test_format_weapon(self):
        weapon = {
            "name": "Skyward Blade", "type": "Sword", "rarity": 5,
            "baseAttack": 48, "subStat": "Energy Recharge%",
            "passiveName": "Sky-Piercing Fang",
            "passiveDesc": "Increases DMG.",
            "location": "Gacha", "id": "skyward-blade",
        }
        text = _format_weapon(weapon)
        assert "Skyward Blade" in text
        assert "单手剑" in text
        assert "★★★★★" in text
        assert "48" in text
        assert "Energy Recharge%" in text
        assert "Sky-Piercing Fang" in text
        assert "Gacha" in text

    def test_format_artifact(self):
        artifact = {
            "name": "Gladiator's Finale", "max_rarity": 5,
            "2-piece_bonus": "ATK +18%.",
            "4-piece_bonus": "If the character uses Sword, Claymore or Polearm, increases Normal Attack DMG by 35%.",
            "id": "gladiators-finale",
        }
        text = _format_artifact(artifact)
        assert "Gladiator's Finale" in text
        assert "★★★★★" in text
        assert "ATK +18%" in text
        assert "Normal Attack DMG by 35%" in text

    def test_cn_name_mapping(self):
        assert _cn("hu-tao", CN_NAMES) == "胡桃"
        assert _cn("zhongli", CN_NAMES) == "钟离"
        assert _cn("nonexistent", CN_NAMES) == "nonexistent"

    def test_vision_cn_mapping(self):
        assert _cn("Pyro", VISION_CN) == "火"
        assert _cn("Hydro", VISION_CN) == "水"
        assert _cn("Geo", VISION_CN) == "岩"

    def test_weapon_cn_mapping(self):
        assert _cn("Sword", WEAPON_CN) == "单手剑"
        assert _cn("Bow", WEAPON_CN) == "弓"
        assert _cn("Catalyst", WEAPON_CN) == "法器"

    def test_format_character_minimal(self):
        char = {
            "id": "minimal", "name": "Minimal",
        }
        text = _format_character(char)
        assert "Minimal" in text

    def test_crawl_all_returns_list_of_dicts(self):
        import asyncio
        from app.services.genshin_crawler import crawl_all

        # We can't test the full network call reliably, but we can verify
        # the function exists and its signature
        import inspect
        sig = inspect.signature(crawl_all)
        ret = sig.return_annotation
        assert ret.__name__ == "list" or str(ret) == "list[dict[str, str]]"

    def test_format_character_ascension_materials(self):
        char = {
            "id": "test", "name": "TestChar", "title": "Title",
            "vision": "Pyro", "weapon": "Sword", "gender": "Female",
            "nation": "Liyue", "affiliation": "Test", "rarity": 5,
            "constellation": "Test", "birthday": "0000-01-01",
            "description": "Test.",
            "skillTalents": [], "passiveTalents": [], "constellations": [],
            "ascension_materials": {
                "level_20": [{"name": "Agnidus Agate Sliver", "value": 1}],
            },
        }
        text = _format_character(char)
        assert "Agnidus Agate Sliver" in text
