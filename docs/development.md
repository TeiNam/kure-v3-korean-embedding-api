# 개발

```bash
uv sync
uv run pytest -q            # 기본 테스트. 모델이 필요 없다
uv run pytest -m model -q   # 실제 모델 3종을 로드해 공식 API 응답과 비교한다
```

`-m model` 테스트는 `tests/fixtures/` 에 저장한 공식 API 응답(2026-11-12, 2026-11-30 수집)과 비교한다. 밀집·희소 벡터는 코사인 유사도 0.999 이상, 리랭크 점수는 차이 최대 0.02·평균 0.003 이하여야 통과한다.

fixture 를 다시 받으려면 공식 API 키가 필요하다. `v3`, `sparse`, `rerank` 중 하나를 고른다.

```bash
KURE_API_KEY=<공식 키> uv run python scripts/collect_official_fixtures.py --target v3
```

- 검색 효과 평가: [평가 문서](eval/2026-11-30-sparse-rerank-eval.md)
- 지연과 메모리 측정: [측정 문서](performance.md)
- 설계 기록: [superpowers/specs](superpowers/specs/)
