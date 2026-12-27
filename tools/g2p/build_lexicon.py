#!/usr/bin/env python3
"""Build the text form of the G2P dictionary from sentences that Open JTalk has analyzed.

    pip install pyopenjtalk-plus==0.4.1.post11
    python3 tools/g2p/build_lexicon.py --words 60000 --out lexicon.tsv sentences.txt[:weight] ...
    karikari build-dict --lexicon lexicon.tsv --out ja.kkgd

Each input has one sentence per line, and `:weight` counts its words that many times. The words come
from the dictionary of pyopenjtalk-plus (NAIST-jdic and UniDic, both BSD). Costs are negative log2
probabilities in units of 1/4 bit of a class bigram and word unigram model of the sentences.
"""

import argparse
import collections
import math
import multiprocessing
import re
import sys
import unicodedata

Counter = collections.Counter
SMALL_KANA = "ァィゥェォャュョヮ"
PASSIVE = {"れ": "れる", "られ": "られる", "せ": "せる", "させ": "させる", "すぎ": "すぎる"}
EDGE = ("edge",)
NUMBER = ("名詞", "数")
PLACE = ("名詞", "数", "位")
# Words that Open JTalk splits and reads wrongly: surface, katakana, accent, a word like it.
EXTRA_WORDS = [
    ("恐れ入り", "オソレイリ", 2, "入り"),
    ("恐れ入る", "オソレイル", 2, "入る"),
    ("木の実", "キノミ", 1, "果実"),
]
Morph = collections.namedtuple("Morph", "surface pos g1 g2 ctype cform pron accent rule")


def analyze(line):
    """Returns the words of a sentence, and whether each joins the word before it."""
    import pyopenjtalk

    try:
        raw, final = pyopenjtalk.run_mecab(line), pyopenjtalk.run_frontend(line)
    except Exception:  # A few characters are not accepted. The sentence is only a sample.
        return None
    words = []
    for feature in raw:
        f = feature.split(",")
        if len(f) < 12 or "/" not in f[-2]:
            return None
        accent = f[-2].split("/")[0]
        accent = int(accent) if accent.isdigit() else 0
        words.append(Morph(",".join(f[:-11]), f[-11], f[-10], f[-9], f[-7], f[-6], f[-3], accent, f[-1]))
    if [w.surface for w in words] != [f["string"] for f in final]:
        return words, None
    for i, (word, f) in enumerate(zip(words, final)):
        # Open JTalk corrects some readings from the context, but those of numbers belong to the
        # number before them.
        if (word.g1 != "数" or word.surface == "何") and word.g2 != "助数詞":
            words[i] = word._replace(pron=f["pron"])
    return words, [f["chain_flag"] == 1 for f in final]


def mora_count(kana):
    return sum(c not in SMALL_KANA for c in kana)


def conjugation(word):
    for form in ("未然ウ", "未然", "連用タ", "連用", "基本", "仮定", "命令"):
        if word.cform.startswith(form):
            return form
    return ""


def context(word, frequent):
    """The row and column of a word in the link table."""
    pos, g1, form = word.pos, word.g1, conjugation(word)
    if pos in ("助詞", "助動詞"):
        known = word.surface if frequent[word.surface, pos, g1] >= 3000 else ""
        return (pos, g1, known or (word.ctype if pos == "助動詞" else ""), form if pos == "助動詞" else "")
    if pos == "動詞":
        kind = word.ctype[:2] if word.ctype[:2] in ("一段", "サ変", "カ変") else "五段"
        if g1 == "自立" and re.fullmatch("な[っりるられろ]|でき(る|れ|)", word.surface):
            kind += "なる"  # Joins an adjective before it, unlike other verbs.
        elif kind == "サ変" and not re.fullmatch("する|し|さ|せ|すれ|しろ|せよ|しよ|すりゃ", word.surface):
            kind += "愛する"
        return (pos, g1, kind, form)
    if pos == "形容詞":
        return (pos, g1, form)
    if pos == "名詞":
        if g1 == "数":
            return PLACE if word.surface in "十百千万億兆" else NUMBER
        if g1 == "接尾":
            return (pos, g1, word.g2)
        return (pos, g1, "人名") if word.g2 == "人名" else (pos, g1)
    if pos == "記号":
        return EDGE
    return ("感動詞",) if pos in ("フィラー", "その他", "感動詞") else (pos, g1)


def accent_rules(word):
    """The accent rules of Open JTalk for a word that joins the phrase before it, as (prefix, pull,
    four rules of kind, addend and whether the word's own accent is added)."""
    chain, base = word.rule, word.surface
    if word.pos == "動詞" and word.ctype.startswith("一段") and word.g1 in ("接尾", "非自立"):
        for stem, verb in PASSIVE.items():
            if base.startswith(stem) and len(base) <= len(verb):
                base = verb
    if chain.startswith("P"):
        prefix = {"P1": 1, "P2": 2, "P6": 3, "P14": 4}.get(chain.split("@")[0], 1)
        return prefix, 0, (("keep", 0, 0),) * 4
    pull = 0
    if word.ctype == "特殊・マス":
        pull = 3 if word.cform == "未然形" else 2
    elif word.ctype == "特殊・ナイ" or (base == "う" and word.pos == "助動詞"):
        pull = 1
    if base in PASSIVE.values():
        return 0, pull, ((("set", 0, 1) if word.accent else ("flatten", 0, 0)),) * 4
    if base == "う" and word.pos == "助動詞":
        return 0, pull, (("if_flat", 0, 0),) * 4
    if chain in ("*", "-1") and word.pos == "動詞" and word.g1 in ("接尾", "非自立"):
        if word.accent:
            return 0, pull, (("set", 0, 1),) * 3 + (("if_flat", 0, 1),)
        return 0, pull, (("keep", 0, 0),) * 4
    if base == "ん" and word.g1 == "非自立":
        return 0, pull, (("keep", 0, 0), ("if_flat", 0, 0)) * 2
    rules = []
    for before in (["名詞"], ["動詞"], ["形容詞"], ["助詞", "助動詞"]):
        kind, add = "F1", 0
        for part in chain.split("/") if chain != "*" else []:
            pos, _, rule = part.rpartition("%")
            if not pos or pos in before:
                kind, _, number = rule.partition("@")
                add = int(number.split(",")[0]) if number else 0
                break
        rules.append(
            {
                "F2": ("if_flat", add, 0),
                "F3": ("if_accented", add, 0),
                "F4": ("set", add, 0),
                "F5": ("flatten", 0, 0),
                "C1": ("set", add, 1),
                "C2": ("set", 1, 0),
                "C3": ("last_mora", 0, 0),
                "C4": ("flatten", 0, 0),
            }.get(kind, ("keep", 0, 0))
        )
    return 0, pull, tuple(rules)


def describe(word, frequent):
    """Returns (context, class, normalized surface, pronunciation, accent)."""
    pron = word.pron.replace("’", "")
    accent, morae = word.accent, mora_count(pron)
    # たべ falls on べ alone, but on た before て and た.
    if word.ctype.startswith("一段") and word.cform == "連用形" and accent == morae > 1:
        accent -= 1
    ctx = NUMBER if word.surface == "何" and pron == "ナン" else context(word, frequent)
    category = {"名詞": 0, "動詞": 1, "形容詞": 2}.get(word.pos, 3)
    surface = unicodedata.normalize("NFKC", word.surface).lower()
    return ctx, (ctx, category, accent_rules(word)), surface, pron, accent if accent <= 15 else 0


def count(sentences, frequent):
    """Counts words, context bigrams, contexts, and how often a context joins another one."""
    words, bigrams, contexts = Counter(), Counter(), Counter()
    joins = collections.defaultdict(lambda: [0, 0])
    cache = {}
    for weight, morphs, joined in sentences:
        before = EDGE
        for i, morph in enumerate(morphs):
            if morph not in cache:
                cache[morph] = describe(morph, frequent)
            described = cache[morph]
            ctx = described[0]
            if ctx == NUMBER and "０" <= morph.surface[0] <= "９":
                if before != NUMBER:
                    bigrams[before, NUMBER] += weight
                    contexts[NUMBER] += weight
                before = NUMBER
                continue
            if ctx == EDGE and before == EDGE:
                continue
            words[described[1:]] += weight
            contexts[ctx] += weight
            bigrams[before, ctx] += weight
            if joined and EDGE not in (before, ctx):
                joins[before, ctx][joined[i]] += weight
            before = ctx
        if before != EDGE:
            bigrams[before, EDGE] += weight
            contexts[EDGE] += weight
    return words, bigrams, contexts, joins


def nearest_context(ctx, kept):
    if ctx in kept or ctx == EDGE:
        return ctx
    return max(
        (c for c in kept if c != EDGE),
        key=lambda c: sum(w for a, b, w in zip(c, ctx, (8, 4, 1, 2)) if a == b) - (len(c) > len(ctx)),
    )


def nearest_class(cls, kept):
    if cls in kept:
        return cls
    (ctx, category, rules) = cls
    for same in (
        lambda c: c[0] == ctx and c[2] == rules,
        lambda c: c[1] == category and c[2] == rules and c[0][0] == ctx[0],
        lambda c: c[0] == ctx,
        lambda c: c[0][0] == ctx[0],
        lambda c: True,
    ):
        found = next(filter(same, kept), None)
        if found:
            return found


def write_lexicon(out, counts, num_words, num_contexts, num_classes):
    words, bigrams, contexts, joins = counts
    kept = [c for c, _ in contexts.most_common(num_contexts)]
    kept += [c for c in (NUMBER, PLACE) if c not in kept]
    kept = [EDGE] + [c for c in kept if c != EDGE]
    context_of = {c: nearest_context(c, kept) for c in contexts}
    index = {c: i for i, c in enumerate(kept)}

    merged, class_counts = Counter(), Counter()
    for ((ctx, category, rules), surface, pron, accent), n in words.items():
        if ctx != EDGE:
            cls = (context_of[ctx], category, rules)
            merged[cls, surface, pron, accent] += n
            class_counts[cls] += n
    classes = [c for c, _ in class_counts.most_common(num_classes)]
    kept_classes = dict.fromkeys(classes)

    entries = collections.defaultdict(Counter)
    for (cls, surface, pron, accent), n in merged.items():
        readable = re.fullmatch("[ァ-ヶー]+", pron) and 0 < len(surface) <= 15
        if readable and not re.search("[0-9]", surface):
            entries[surface][pron, accent, nearest_class(cls, kept_classes)] += n
    for surface, pron, accent, like in EXTRA_WORDS:
        if entries[like]:
            entries[surface][pron, accent, entries[like].most_common(1)[0][0][2]] += 1500

    chosen = []
    for surface, readings in entries.items():
        total, seen = sum(readings.values()), set()
        for (pron, accent, cls), n in readings.most_common():
            # One accent for each pronunciation and context, and no reading that is an accident.
            if (n >= total * 0.004 or n >= 200) and (pron, cls[0]) not in seen:
                seen.add((pron, cls[0]))
                chosen.append((n, surface, pron, accent, cls))
    # Single kanji are kept even when they are rare, as they read the words that are not here.
    kanji = lambda e: len(e[1]) == 1 and "一" <= e[1] <= "龥" and e[0] >= 2
    chosen.sort(key=lambda e: (not kanji(e), -e[0], e[1:4]))
    chosen = chosen[:num_words]
    per_context = Counter()
    for n, _, _, _, cls in chosen:
        per_context[cls[0]] += n

    pairs, joined = Counter(), collections.defaultdict(lambda: [0, 0])
    by_second = collections.defaultdict(lambda: [0, 0])
    for (a, b), n in bigrams.items():
        pairs[context_of[a], context_of[b]] += n
    for (a, b), (no, yes) in joins.items():
        for total in (joined[context_of[a], context_of[b]], by_second[context_of[b]]):
            total[0] += no
            total[1] += yes
    first, second = Counter(), Counter()
    for (a, b), n in pairs.items():
        first[a] += n
        second[b] += n
    everything = sum(second.values())
    cost = lambda p: round(-4 * math.log2(p))

    class_index = {c: i for i, c in enumerate(classes)}
    first_class = lambda ctx: next(i for i, c in enumerate(classes) if c[0] == ctx)
    tables = [len(kept), len(classes), first_class(("名詞", "一般")), first_class(NUMBER)]
    print("D", *tables, sep="\t", file=out)
    for a in kept:
        row = []
        for b in kept:
            p = (pairs[a, b] + 40 * second[b] / everything) / (first[a] + 40)
            no, yes = joined[a, b] if sum(joined[a, b]) >= 3 else by_second[b]
            row.append(f"{min(127, cost(p)) if p else 127}{'+' if yes > no else ''}")
        print("M", " ".join(row), sep="\t", file=out)
    for ctx, category, (prefix, pull, rules) in classes:
        flags = [int(ctx[1:3] == ("接尾", "助数詞")), int(ctx[1:2] == ("数",))]
        rules = [f"{kind},{max(-8, min(7, add))},{own}" for kind, add, own in rules]
        fields = [index[ctx], category, *flags, prefix, pull, *rules, "/".join(ctx)]
        print("C", *fields, sep="\t", file=out)
    for n, surface, pron, accent, cls in sorted(chosen, key=lambda e: (e[1], -e[0], e[2])):
        c = min(255, cost(n / per_context[cls[0]]))
        print("W", surface, pron, accent, class_index[cls], c, sep="\t", file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="sentences.txt or sentences.txt:weight")
    parser.add_argument("--out", required=True)
    parser.add_argument("--words", type=int, default=60000)
    parser.add_argument("--contexts", type=int, default=118)
    parser.add_argument("--classes", type=int, default=250)
    parser.add_argument("--jobs", type=int, default=multiprocessing.cpu_count())
    args = parser.parse_args()

    # Equal words share one object, as there are millions of them.
    pool_of_words, sentences, frequent = {}, [], Counter()
    with multiprocessing.Pool(args.jobs) as pool:
        for path in args.inputs:
            path, _, weight = path.partition(":")
            with open(path, encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
            for result in pool.imap(analyze, lines, chunksize=500):
                if result:
                    morphs = [pool_of_words.setdefault(m, m) for m in result[0]]
                    sentences.append((int(weight or 1), morphs, result[1]))
                    frequent.update((m.surface, m.pos, m.g1) for m in morphs)
    print(f"{len(sentences)} sentences, {len(pool_of_words)} distinct words", file=sys.stderr)
    counts = count(sentences, frequent)
    with open(args.out, "w", encoding="utf-8") as out:
        write_lexicon(out, counts, args.words, args.contexts, args.classes)


if __name__ == "__main__":
    main()
