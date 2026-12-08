# 최종 구성 선택 (val만 사용, test 평가 전에 동결)

이 파일을 커밋한 뒤에 test를 한 번 평가한다. test 결과를 보고 아래 구성을 바꾸지 않는다.

## 최종 모델 `final`

- 후보 묶음 4개 (각 seed 0–4, `configs/final_*.yaml`): char BiLSTM / eojeol BiLSTM / morph BiLSTM(word2vec 초기화) / cngram 임베딩 가방, 모두 수작업 특징 5묶음 포함
- 특성마다 공집합이 아닌 부분집합 15개를 보정 후 val QWK(split-half 10회)로 비교 (`analysis/select_ensemble.py`, `results/tables/ensemble_selection.csv`)
- 선택: **두 특성 모두 char + eojeol** (seed 5개 × 2묶음 = 실행 10개의 예측 평균) → `configs/ensembles/final.yaml`
- 점수 경계: val 전체에서 맞춤 (`results/ensembles/final/thresholds.json`)

| 특성 | 경계 (1.5, 2.5, 3.5, 4.5 대신) |
|---|---|
| expression_2 | 2.100, 3.100, 3.825, 4.275 |
| content_2 | 2.100, 2.925, 3.325, 3.900 |

## 근거 (보정 후 val QWK, split-half)

| 구성 | expression_2 | content_2 | 평균 |
|---|---|---|---|
| tfidf + 보정 | 0.601 | 0.383 | 0.492 |
| s1_bow_w2v (seed 평균) | 0.476 | 0.391 | 0.434 |
| s2_char (seed 평균) | 0.645 | 0.328 | 0.486 |
| s4_eojeol_feat (seed 평균) | 0.639 | 0.407 | 0.523 |
| **final** | 0.693 | 0.428 | 0.560 |

부분집합 상위 5개:

| 특성 | 묶음 | 보정 후 val QWK |
|---|---|---|
| expression_2 | char+eojeol | 0.6928 |
| expression_2 | char+eojeol+morph | 0.6797 |
| expression_2 | char | 0.6734 |
| expression_2 | char+morph | 0.6713 |
| expression_2 | char+eojeol+cngram | 0.6691 |
| content_2 | char+eojeol | 0.4266 |
| content_2 | char+eojeol+morph | 0.4233 |
| content_2 | eojeol+morph+cngram | 0.4205 |
| content_2 | char+eojeol+morph+cngram | 0.4200 |
| content_2 | char+eojeol+cngram | 0.4189 |

15개 중 고른 값이라 조금 낙관적이다. 선택에 쓰지 않은 반쪽으로 다시 잰 값은 `results/tables/selection_bias.csv`에 따로 남긴다.

## test에서 함께 평가할 비교 모델 (모두 val로 경계를 맞춘 것; 공식 반올림 값도 같이 보고)

| 이름 | 구성 |
|---|---|
| constant, surface, tfidf | 공식 `baseline.py` 출력 그대로 |
| tfidf_cal | tfidf + val로 맞춘 경계 (`configs/ensembles/tfidf_cal.yaml`) |
| s1_bow_w2v | 형태소 임베딩 가방 + Part 1 word2vec 초기화, seed 3개 평균 + 보정 |
| s2_char | 글자 BiLSTM, seed 3개 평균 + 보정 |
| s4_eojeol_feat | 어절 BiLSTM + 수작업 특징, seed 3개 평균 + 보정 |
| final_raw | final의 보정 전 평균 (공식 반올림) |
| final | 위 최종 모델 |
