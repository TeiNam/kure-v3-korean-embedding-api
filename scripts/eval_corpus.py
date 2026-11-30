"""위키문헌 원문(wikitext)을 장면 크기 조각으로 나눠 eval/corpus.json 을 만든다.

사용: uv run python -I scripts/eval_corpus.py <raw_dir> eval/corpus.json
raw_dir 에는 `<제목>.txt`(위키문헌 action=raw 결과)가 있다. 저작권 만료 작품만 쓴다.
"""
import json
import re
import sys
from pathlib import Path

TARGET_CHARS = 600  # 조각 목표 길이 — 웹소설 장면 하나 정도
MAX_PARAGRAPH_CHARS = 1200  # 이보다 긴 문단은 문장 단위로 다시 나눈다

STORIES = {  # 파일 이름 → (id 접두어, 지은이). 지은이 모두 1963년 이전 사망 — 국내 저작권 만료
    "운수_좋은_날": ("unsu", "현진건"),
    "B사감과_러브레터": ("bsagam", "현진건"),
    "봄봄": ("bombom", "김유정"),
    "동백꽃": ("dongbaek", "김유정"),
    "메밀꽃_필_무렵": ("memil", "이효석"),
    "감자": ("gamja", "김동인"),
    "레디메이드_인생": ("readymade", "채만식"),
    "물레방아": ("mulle", "나도향"),
}


def strip_wikitext(raw: str) -> str:
    text = re.sub(r"\{\{[^{}]*\}\}", "", raw, flags=re.DOTALL)  # 머리말 등 틀
    text = re.sub(r"<ref[^>]*>.*?</ref>|<[^>]+>", "", text, flags=re.DOTALL)
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)  # [[링크|글]] → 글
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"^=+.*?=+\s*$", "", text, flags=re.MULTILINE)  # 소제목 줄
    return text


def paragraphs(text: str) -> list[str]:
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n|\n(?=\s)", text)]
    out = []
    for p in (p for p in paras if p):
        if len(p) <= MAX_PARAGRAPH_CHARS:
            out.append(p)
            continue
        out.extend(s for s in re.split(r"(?<=[.?!…”\"])\s+", p) if s)
    return out


def chunk(paras: list[str]) -> list[str]:
    chunks, current = [], ""
    for p in paras:
        if current and len(current) + len(p) > TARGET_CHARS:
            chunks.append(current)
            current = p
        else:
            current = f"{current} {p}".strip()
    if current:
        chunks.append(current)
    return chunks


def main(raw_dir: Path, out: Path) -> None:
    corpus = []
    for name, (prefix, author) in STORIES.items():
        title = name.replace("_", " ")
        pieces = chunk(paragraphs(strip_wikitext((raw_dir / f"{name}.txt").read_text())))
        corpus.extend({"id": f"{prefix}-{i:02d}", "title": title, "author": author, "text": t}
                      for i, t in enumerate(pieces))
    assert len({c["id"] for c in corpus}) == len(corpus), "조각 id 중복"
    assert all("{{" not in c["text"] and "[[" not in c["text"] for c in corpus), "위키 문법 잔존"
    out.write_text(json.dumps(corpus, ensure_ascii=False, indent=1))
    print(f"{len(corpus)} chunks, avg {sum(len(c['text']) for c in corpus) // len(corpus)} chars → {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
