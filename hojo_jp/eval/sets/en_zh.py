"""hojo_en_zh_v1: hand-written English / Mandarin sentences for the retention check (EXP-022).

The same sentences are synthesized with the public (pre-adaptation) weights and with the
Japanese-adapted checkpoint, transcribed by ASR, and scored with WER (English) / CER
(Mandarin) by :mod:`hojo_jp.eval.multilingual`. All sentences are original (treat as
CC0-1.0), except two English and two Mandarin sentences carried over from
``scripts/smoke/sentences.json`` (EXP-001: ``en2``, ``en3``, ``zh2``, ``zh3``) for
continuity; the smoke sentences that contain times or numbers were left out.

Writing rules (so that ASR spelling variants do not move the error rate):

* no Arabic numerals, no number words, no abbreviations, no symbols;
* English: no hyphenated words, no contractions, no words with British / American
  spelling variants (colour, centre, travellers, cancelled, neighbours, ...);
* Mandarin: simplified characters, no counted quantities (Whisper tends to write those as
  digits), the third-person pronoun avoided where 他 / 她 / 它 would be ambiguous;
* lengths spread over roughly 8-25 words (English) and 10-35 characters (Mandarin,
  punctuation excluded) across everyday, news-style and explanatory sentences.
"""

from __future__ import annotations

from collections.abc import Sequence

from hojo_jp.eval.manifest import EvalItem, EvalSet

__all__ = [
    "EN_SENTENCES",
    "LANGS",
    "LICENSE",
    "NAME",
    "VERSION",
    "ZH_SENTENCES",
    "en_zh_eval_set",
]

NAME = "hojo_en_zh_v1"
VERSION = "1"
LICENSE = "CC0-1.0"
LANGS: tuple[str, ...] = ("en", "zh")

EN_SENTENCES: tuple[str, ...] = (
    # EXP-001 (scripts/smoke/sentences.json en2, en3)
    "Lions hunt their prey with sprints, whereas wolves take advantage of their stamina.",
    "Please remember to bring your umbrella, because it might rain this afternoon.",
    # everyday
    "Could you pass me the salt and pepper, please?",
    "Good morning, everyone, and thank you for coming today.",
    "She opened the window and listened to the birds singing in the garden.",
    "My brother has been learning to play the guitar since last summer.",
    "I usually drink a cup of tea before I start working in the morning.",
    "The restaurant on the corner serves fresh bread and soup every day.",
    "If you feel tired, try to go to bed earlier and turn off your phone.",
    "We walked along the beach until the sun disappeared behind the hills.",
    "Do not forget to lock the door when you leave the house.",
    "Her garden is full of roses and sunflowers.",
    "The baby fell asleep quickly after the long walk.",
    "The children laughed as the little dog chased its tail around the kitchen.",
    "He carefully wrapped the gift in blue paper and tied it with a silver ribbon.",
    "Our friends invited us to dinner, so we baked an apple pie to bring with us.",
    "Turn left at the bakery and walk straight until you see the park.",
    "Before the meeting starts, please make sure that everyone has a copy of the report.",
    # news style
    "The library will close early today because the heating system needs repairs.",
    "The city council voted to build a new bridge across the river next spring.",
    "Heavy snow caused long delays at the airport, and many passengers waited for hours.",
    "The museum is showing a collection of paintings by artists from northern Europe.",
    "Local farmers say the dry weather has made this year's harvest much smaller than expected.",
    "The new train line will connect the airport with the busy shopping district downtown.",
    "The company announced that it would open several new stores across the country this autumn.",
    "Researchers found that regular exercise can improve memory and reduce stress in older adults.",
    "After a long debate, the members of the committee finally reached an agreement.",
    "The weather service has warned residents along the coast to prepare for strong winds and heavy rain tonight.",
    "Although the journey was long and the roads were often muddy, the volunteers delivered food and blankets to every family in the valley before nightfall.",
    # explanatory
    "Scientists believe that the ancient forest was once home to many rare animals.",
    "When water freezes, it expands, which is why pipes sometimes burst during cold winters.",
    "Plants use sunlight to turn water and carbon dioxide into sugar and oxygen.",
    "A rainbow appears when sunlight is bent and reflected inside tiny drops of water.",
    "Bees play an important role in farming because they carry pollen from flower to flower.",
    "Thunder is the sound produced when lightning rapidly heats the air around it.",
    "Whales communicate over great distances using low sounds that travel far through the ocean.",
    "The volcano has been quiet for centuries, yet experts continue to watch it closely for any signs of activity.",
    "A good map helps visitors find their way, but sometimes it is more fun to get a little lost.",
    "In the quiet village, the old clock tower still rings every evening as the shops close and families gather for supper.",
    "Many people enjoy hiking in the mountains during the cool and quiet days of early autumn.",
    "When the storm finally passed, the fishermen sailed back to the small port, tired but grateful that nobody had been hurt at sea.",
)

ZH_SENTENCES: tuple[str, ...] = (
    # EXP-001 (scripts/smoke/sentences.json zh2, zh3)
    "今天天气很好，我们一起去公园散步吧。",
    "他在东京车站换乘新干线，前往大阪。",
    # everyday
    "请把盐和胡椒递给我，谢谢。",
    "出门的时候别忘了锁门。",
    "大家早上好，感谢各位今天的到来。",
    "妹妹打开窗户，听见花园里的小鸟在唱歌。",
    "我弟弟从去年夏天开始学习弹吉他。",
    "我每天早上开始工作之前，都会先喝杯茶。",
    "街角那家餐厅每天都供应新鲜的面包和热汤。",
    "如果你感到疲倦，就早点睡觉，并且把手机关掉。",
    "我们沿着海边散步，直到太阳落到山的后面。",
    "小狗在厨房里追着自己的尾巴转圈，孩子们都笑了起来。",
    "哥哥小心地用蓝色的纸把礼物包好，又系上了银色的丝带。",
    "到了面包店左转，然后一直往前走，就能看到公园。",
    "妈妈正在厨房里做饭，饭菜的香味飘满了整个屋子。",
    "会议开始之前，请确认每个人手里都有报告。",
    # news style
    "图书馆今天提前关门，因为暖气系统需要维修。",
    "市政府决定明年春天在河上修建新的大桥。",
    "大雪导致机场航班严重延误，许多乘客在候机楼等了好几个小时。",
    "这家公司宣布，今年秋天将在全国各地开设多家新店。",
    "研究人员发现，规律的运动可以改善老年人的记忆力，并减轻压力。",
    "经过长时间的讨论，委员会的成员们终于达成了共识。",
    "气象部门提醒沿海居民，今晚可能会有强风和大雨，请提前做好准备。",
    "最近这座城市的房价上涨得很快，年轻人买房越来越难了。",
    "地铁站附近新开了咖啡店，每天早上都排着长长的队。",
    "虽然道路泥泞，志愿者们还是在天黑之前把食物送到了山谷里的每户人家。",
    # explanatory
    "科学家认为，这片古老的森林曾经是许多珍稀动物的家园。",
    "水结冰的时候体积会变大，所以冬天水管有时会冻裂。",
    "植物利用阳光进行光合作用，并且释放出氧气。",
    "雨后天空中出现了彩虹，孩子们高兴地跑到外面去看。",
    "蜜蜂在农业中非常重要，因为蜜蜂会在花朵之间传播花粉。",
    "这座火山已经沉睡了很久，但专家们仍然密切关注火山的动静。",
    "鲸鱼可以用低沉的声音在海洋中进行远距离交流。",
    "秋天的时候，很多人喜欢去山里徒步，享受凉爽安静的空气。",
    "学习外语需要耐心，每天坚持练习才会有进步。",
)

_SENTENCES: dict[str, tuple[str, ...]] = {"en": EN_SENTENCES, "zh": ZH_SENTENCES}


def en_zh_eval_set(langs: Sequence[str] = LANGS, limit_per_lang: int | None = None) -> EvalSet:
    """Build the eval set: ids ``en-001``... / ``zh-001``..., ``subset`` = language.

    ``limit_per_lang`` keeps the first N sentences of each language (the content hash then
    differs from the full set, so summaries record which subset was used).
    """
    if isinstance(langs, str):
        langs = (langs,)
    if limit_per_lang is not None and limit_per_lang < 1:
        raise ValueError("limit_per_lang must be >= 1")
    items: list[EvalItem] = []
    for lang in langs:
        if lang not in _SENTENCES:
            raise ValueError(f"unknown language {lang!r}; expected one of {LANGS}")
        sentences = _SENTENCES[lang]
        if limit_per_lang is not None:
            sentences = sentences[:limit_per_lang]
        items.extend(
            EvalItem(
                id=f"{lang}-{i:03d}",
                text=text,
                category="normal",
                subset=lang,
                source="handwritten",
                meta={"lang": lang},
            )
            for i, text in enumerate(sentences, 1)
        )
    return EvalSet(
        name=NAME,
        version=VERSION,
        items=tuple(items),
        description=(
            "Hand-written English / Mandarin sentences for checking that the Japanese "
            "adaptation keeps the original languages (EXP-022). No numerals, abbreviations "
            "or symbols."
        ),
        license=LICENSE,
    )
