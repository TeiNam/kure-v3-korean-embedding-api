# Sparse·Rerank 효과 측정 (공식 kure.kullm.ai API)

측정일: 2026-11-30. 목적: 이 서버에 `/v1/sparse-embeddings`(KURE-Sparse-base)와 `/v1/rerank`(KURE-Reranker-nano)를 추가할 가치가 있는지, 공식 API(같은 계약)로 먼저 확인한다.

## 방법

- **말뭉치**: 저작권 만료 한국 단편 8편(현진건·김유정·이효석·김동인·채만식·나도향, 위키문헌)을 평균 524자 조각 160개로 나눔 (`scripts/eval_corpus.py` → `eval/corpus.json`). 조각 앞에 `[작품: 제목]` 머리말.
- **질의**: 웹소설 작가가 지난 장면을 찾는 상황을 가정한 30개 (`eval/queries.json`) — 의미 묘사(semantic) 10, 고유명사·특정어(lexical) 10, 대사 기억(dialogue) 10. LLM 이 작성하고 정답 조각을 표시.
- **방식**: dense(`kure-v3`, 2048차원 코사인), sparse(`kure-sparse-base`, 내적), hybrid(두 순위 RRF, k=60), 각 1차 결과 상위 20개를 `kure-reranker-nano` 로 재정렬.
- **재현**: `uv run --env-file .env python scripts/eval_retrieval.py` (응답은 `eval/.cache/` 에 캐시, 약 110요청·3분).

## 결과

| 방식 | R@1 | R@5 | R@10 | MRR@10 |
|---|---|---|---|---|
| dense | 0.53 | 0.67 | 0.73 | 0.59 |
| sparse | 0.73 | 0.93 | 0.93 | 0.80 |
| hybrid | 0.57 | 0.80 | 0.87 | 0.67 |
| dense+rerank | 0.80 | 0.83 | 0.83 | 0.82 |
| **hybrid+rerank** | **0.83** | **0.90** | **0.90** | **0.87** |

질의 유형별 MRR@10:

| 방식 | semantic | lexical | dialogue |
|---|---|---|---|
| dense | 0.29 | 0.93 | 0.54 |
| sparse | 0.52 | 1.00 | 0.90 |
| hybrid | 0.45 | 0.95 | 0.60 |
| dense+rerank | 0.55 | 1.00 | 0.90 |
| hybrid+rerank | 0.70 | 1.00 | 0.90 |

## 해석

1. **리랭커(nano, 149M)가 가장 큰 개선**이다. dense R@1 0.53 → 0.80, hybrid 0.57 → 0.83. 세 유형 모두 올랐다.
2. **Sparse-base 는 단독으로도 강하다** (R@5 0.93). 대사(0.54 → 0.90)와 고유명사에서 dense 를 앞선다.
3. **dense 가 의미 질의에서 약했다** (MRR 0.29). 오답 질의를 보면 정답이 53·80·82위까지 밀렸는데, 1920~30년대 문어체·사투리(「봄봄」 등)를 현대어 질의로 찾는 상황이라 dense 에 불리했던 것으로 본다 — **현대 웹소설에서도 그럴지는 알 수 없다.**
4. 리랭크 없는 hybrid 는 sparse 단독보다 낮다(dense 가 약해서 RRF 가 끌어내림). 리랭크를 붙이면 hybrid 가 1차 후보를 가장 잘 모아 최고 점수가 된다.
5. `[작품: 제목]` 머리말은 dense 를 약간 떨어뜨렸다(머리말 없이: lexical MRR 0.93 → 1.00, dialogue 0.54 → 0.61, semantic 변화 없음). 제목만 넣는 머리말은 도움이 안 된다 — 회차 요약·등장인물처럼 내용이 있는 머리말은 별도로 재야 한다.

## 결론

v3 + Sparse-base + Reranker-nano 구성을 뒷받침한다. 우선순위는 **Reranker-nano > Sparse-base** (리랭커가 작고 효과가 크다).

## 한계

- 질의 30개(유형당 10개)라 한 질의가 0.1 이다. 큰 차이(리랭크 효과)만 믿을 만하다.
- 질의를 LLM 이 썼고 정답도 같은 LLM 이 표시했다.
- 말뭉치가 근대 문어체라 현대 웹소설·뉴스와 다르다. collector 뉴스는 측정하지 않았다.
- 공식 API 응답 지연은 재지 않았다(자체 서버 속도와 무관).
