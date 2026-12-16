"""Resolve delivery instructions before applying voice preset defaults."""
import re

FIELDS = ("emotion_text", "emotion", "emo_text", "instructions", "instruct")

# The v5 style encoder was trained with Japanese and English captions.
# Translate only fully recognized phrases, never guess from a substring of a
# negative instruction such as “不要生气”.
_STYLES = {
    "开心|快乐|高兴|愉快|喜悦": "明るく嬉しそうに",
    "兴奋|激动|元气|活泼": "元気いっぱいで興奮した様子で",
    "温柔|轻柔|柔和": "優しく柔らかな口調で",
    "温暖|安慰|治愈": "温かく相手を安心させるように",
    "平静|冷静|淡定": "落ち着いた穏やかな口調で",
    "普通|正常|中性|自然": "自然で淡々とした口調で",
    "难过|悲伤|伤心|悲痛": "悲しそうに沈んだ声で",
    "失落|沮丧|失望": "がっかりした力のない声で",
    "委屈|哭腔|快哭了|哽咽": "泣き出しそうに声を震わせながら",
    "生气|愤怒|恼火": "怒りを込めて強い口調で",
    "害羞|羞涩|不好意思": "照れくさそうに恥ずかしげに",
    "撒娇|娇嗔": "甘えるような可愛らしい口調で",
    "傲娇": "照れ隠しに少しつっけんどんな口調で",
    "惊讶|吃惊|震惊": "驚いて思わず声を上げるように",
    "惊喜": "思いがけない喜びに声を弾ませて",
    "害怕|恐惧|恐慌": "怯えて震える声で",
    "紧张|不安|焦虑": "緊張して不安そうに",
    "着急|急切|焦急": "焦って急き込むように",
    "期待": "わくわくした様子で",
    "开心地笑|带着笑意|带着微笑|微笑|带笑": "微笑みながら",
    "调皮|俏皮": "いたずらっぽく楽しげに",
    "严肃|认真": "真剣な口調で",
    "疲惫|疲倦|困倦|困": "眠そうに疲れた声で",
    "冷淡|冷漠": "そっけない冷たい口調で",
    "无奈": "困ったように諦め気味に",
    "耳语|低语|悄悄话": "ささやくように",
    "轻声|小声|声音轻一点": "声を抑えて静かに",
    "大声|响亮": "大きくはっきりした声で",
    "慢速|慢慢|慢一点|语速慢|语速稍慢|语速慢一点|语速放慢": "ゆっくりと",
    "快速|快一点|语速快|语速稍快|语速快一点": "早口で",
}
_WORDS = {word: style for words, style in _STYLES.items() for word in words.split("|")}
_PHRASE = re.compile(
    r"(?:用|以)?(非常|很|特别|十分|有点|有些|稍微|略微|一点|带点|带着一点点|带着一点)?"
    r"(" + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")"
    r"(?:的语气|的口吻|地|的)?(?:说话|说|朗读)?"
)


def caption(text):
    parts = re.split(r"[，、,。！？!；;\s]+|并且|而且|又|但是|但|且|(?<!柔)和", text)
    phrases = []
    for part in filter(None, parts):
        match = _PHRASE.fullmatch(part)
        if not match:
            return text
        degree, word = match.groups()
        modifier = "" if not degree else "とても" if degree in ("非常","很","特别","十分") else "少し"
        phrases.append(modifier + _WORDS[word])
    return "、".join(phrases) + "話す" if phrases else text


def apply_emotion(opts):
    value = None
    for key in FIELDS:
        raw = opts.pop(key, None)
        if raw is None:
            continue
        if not isinstance(raw, str):
            raise ValueError(f"{key} must be a string")
        if not value and raw.strip():
            value = raw.strip()
    style = opts.get("style_caption")
    if style is not None and not isinstance(style, str):
        raise ValueError("style_caption must be a string")
    if value and not (style or "").strip():
        opts["style_caption"] = caption(value)
