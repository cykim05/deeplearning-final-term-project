# test 접근 기록

test 정답으로 채점한 모든 경우를 적는다. 모델 선택은 모두 train/val로 했다.

| 시각 (KST) | 커밋 | 대상 | 이유 |
|---|---|---|---|
| 2026-12-08 11:31 | b5eef40 | constant, surface, tfidf (`baseline.py`) | 공식 기준선 재현: 평가 파이프라인이 공식과 같은지 확인 (수치가 과제 README 표와 소수 셋째 자리까지 일치) |
| 2026-12-08 13:40 | 2b62114 | constant, surface, tfidf, tfidf_cal, s1_bow_w2v, s2_char, s4_eojeol_feat, final, final_raw | results/selection.md 동결(93e911b) 뒤 최종 평가: 기준선, 단계 대표, 최종(보정 전/후) |
