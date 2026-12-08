# 한국어 서술형 글 자동 채점: 어법은 글자에, 구체성은 단어에 (Part 2)

숭실대학교 딥러닝(2026-2) 기말 프로젝트. 과제 명세: [ssuai/toy_aes](https://github.com/ssuai/toy_aes).
[Part 1: 한국어 word2vec](https://github.com/cykim05/korean_word2vec)에서 numpy로 구현한 CBOW를 이어받아,
《밑바닥부터 시작하는 딥러닝 2》의 계층(4장 임베딩 → 6장 LSTM → 8장 어텐션)을 단계적으로 쌓아
학생 글의 **어법의 적절성**(`expression_2`)과 **설명의 구체성**(`content_2`)을 예측한다.
보고서: [`report/20243053.pdf`](report/20243053.pdf)

모든 신경망 계층의 forward/backward는 이 저장소에서 numpy로 직접 썼다. GPU에서는 교재 `common/np.py`처럼 같은 코드를
cupy로 돌린다 (cupy는 배열 라이브러리로만 쓰고 자동 미분은 쓰지 않는다). 딥러닝 라이브러리와 사전학습 언어 모델은 쓰지 않았다.

## 요약

- **최종 모델** (글자 BiLSTM + 어절 BiLSTM, 각각 seed 5개, Kiwi 특징 포함, val에서 맞춘 점수 경계):
  test QWK **어법 0.667, 구체성 0.417**. 공식 tf-idf 기준선 0.481 / 0.254, 채점자 간 일치 0.945 / 0.575.
  같은 경계 보정을 한 tf-idf보다도 어법 +0.078, 구체성 +0.049 높고, paired bootstrap 95% 구간이 all·seen·unseen 모두에서 0을 넘는다.
  채점자 간 일치는 엄밀한 상한이 아니라 참고값이다 (모델은 두 채점자 각각과 비교되고 그 평균을 학습한다).
- **어법은 글자에, 구체성은 단어에.** 입력 단위와 특성이 엇갈린다: 글자·자모 모델이 어법에서 가장 좋고 구체성에서 가장 나쁘며,
  단어 수준 모델(어절·형태소)은 그 반대다 (글자 대 단어 수준 상호작용 +0.149, 95% 구간 [0.114, 0.183]; 글자 대 형태소 +0.202 [0.163, 0.242]).
  구체성에서 어절과 형태소는 비슷하다(0.346 대 0.349).
- **왜 그런가: 오류 주입 실험.** 띄어쓰기 12개를 지우면 글자 모델의 어법 점수는 2점 떨어지지만 형태소 모델은 전혀 변하지 않는다.
  형태소 분석기가 띄어쓰기를 버리기 때문이다.
- **구체성 점수는 속일 수 있다 (재학습 없는 개입 실험).** val 500편 끝에 지시문 핵심어를 나열한 한 줄을 붙이면 최종 모델의 구체성 예측이
  +0.80 오르고(71%의 글이 반올림 점수 상승), 다른 지시문의 구체적인 문장 3개를 붙이면 +0.52 오른다. 문장 순서를 섞으면 어느 모델도 변하지 않는다.
  수작업 특징을 원래 글 값으로 고정하면 핵심어 효과는 사라진다: 핵심어 특징이 속기 쉬운 곳이면서, 다른 지시문의 글로 통째로 바꿨을 때
  점수를 거의 안 올리게(+0.12, tf-idf는 +0.82) 막아 주는 곳이기도 하다.
- **형태소 분석기는 토크나이저로는 띄어쓰기를 못 보지만, 맞춤법 검사기로는 쓸모 있다.** Kiwi의 띄어쓰기 재교정과 오타 교정에서 뽑은
  특징이 어법 QWK를 +0.064 올린다 (단계별 비교에서 가장 큰 이득).
- **효과가 없었던 것도 그대로 보고한다:** 어텐션 풀링, 채점자 분포(soft label) 학습, 단일 과제 학습, 지시문 조건 어텐션은 seed 간 편차 이내였다.
  어절 모델은 2에폭 뒤 과적합하는데, 정규화를 강하게 해 8에폭 안팎까지 학습시켜도, 11에폭 넘게 학습하는 글자 모델에서도 어텐션의 이득은 없었다.
  글자와 어절을 한 모델에서 함께 읽는 이중 스트림 모델도 두 모델 앙상블을 대신하지 못했다: 어절 스트림은 2에폭에, 글자 스트림은 11에폭 넘어서야
  가장 좋아서, 헤드를 공유하면 구체성(0.406)만, 특성별로 나누면 어법(0.667)만 단일 단위 최고 모델 수준에 이른다.

## 주 결과 (test, 공식 `evaluate.py`)

<!-- main-results:start -->
**expression_2**

| Model | all QWK [95% CI] | MSE | seen QWK [95% CI] | MSE | unseen QWK [95% CI] | MSE |
|---|---|---|---|---|---|---|
| Constant (train mean) | 0.000 [0.000, 0.000] | 1.181 | 0.000 [0.000, 0.000] | 1.187 | 0.000 [0.000, 0.000] | 1.133 |
| Surface features + Ridge | 0.039 [0.024, 0.054] | 1.140 | 0.042 [0.027, 0.058] | 1.144 | 0.008 [-0.006, 0.031] | 1.107 |
| Char tf-idf + Ridge (official) | 0.481 [0.460, 0.501] | 0.714 | 0.504 [0.480, 0.525] | 0.694 | 0.288 [0.224, 0.353] | 0.871 |
| ↳ + calibrated boundaries† | 0.589 [0.566, 0.609] | 0.745 | 0.605 [0.581, 0.626] | 0.723 | 0.450 [0.384, 0.516] | 0.919 |
| Ch.4: bag of morphemes, word2vec init† | 0.476 [0.450, 0.501] | 1.069 | 0.501 [0.473, 0.525] | 0.994 | 0.309 [0.230, 0.389] | 1.657 |
| Ch.6: char BiLSTM† | 0.628 [0.606, 0.650] | 0.806 | 0.654 [0.629, 0.676] | 0.736 | 0.451 [0.370, 0.520] | 1.362 |
| Ch.6: eojeol BiLSTM + Kiwi features† | 0.628 [0.606, 0.649] | 0.707 | 0.651 [0.629, 0.671] | 0.665 | 0.441 [0.368, 0.517] | 1.044 |
| Final ensemble, official rounding | 0.604 [0.582, 0.623] | 0.593 | 0.624 [0.603, 0.644] | 0.567 | 0.438 [0.367, 0.510] | 0.798 |
| ↳ + calibrated boundaries† | **0.667** [0.647, 0.685] | 0.661 | **0.685** [0.665, 0.702] | 0.618 | **0.521** [0.451, 0.586] | 0.999 |
| Human (rater 1 vs rater 2) | 0.945 | – | 0.949 | – | 0.915 | – |

**content_2**

| Model | all QWK [95% CI] | MSE | seen QWK [95% CI] | MSE | unseen QWK [95% CI] | MSE |
|---|---|---|---|---|---|---|
| Constant (train mean) | 0.000 [0.000, 0.000] | 0.682 | 0.000 [0.000, 0.000] | 0.687 | 0.000 [0.000, 0.000] | 0.641 |
| Surface features + Ridge | 0.002 [-0.005, 0.008] | 0.661 | 0.001 [-0.005, 0.009] | 0.667 | 0.003 [0.000, 0.009] | 0.612 |
| Char tf-idf + Ridge (official) | 0.254 [0.233, 0.276] | 0.541 | 0.273 [0.250, 0.296] | 0.521 | 0.061 [0.001, 0.122] | 0.700 |
| ↳ + calibrated boundaries† | 0.368 [0.348, 0.392] | 0.707 | 0.391 [0.367, 0.414] | 0.653 | 0.141 [0.080, 0.199] | 1.135 |
| Ch.4: bag of morphemes, word2vec init† | 0.356 [0.331, 0.382] | 0.802 | 0.391 [0.366, 0.417] | 0.703 | 0.091 [0.037, 0.145] | 1.584 |
| Ch.6: char BiLSTM† | 0.313 [0.289, 0.335] | 0.814 | 0.333 [0.306, 0.357] | 0.749 | 0.129 [0.073, 0.188] | 1.322 |
| Ch.6: eojeol BiLSTM + Kiwi features† | 0.394 [0.372, 0.417] | 0.715 | 0.413 [0.389, 0.437] | 0.686 | 0.204 [0.141, 0.265] | 0.936 |
| Final ensemble, official rounding | 0.310 [0.290, 0.332] | 0.504 | 0.315 [0.290, 0.336] | 0.498 | 0.235 [0.172, 0.291] | 0.552 |
| ↳ + calibrated boundaries† | **0.417** [0.396, 0.439] | 0.632 | **0.429** [0.404, 0.454] | 0.611 | **0.286** [0.225, 0.348] | 0.802 |
| Human (rater 1 vs rater 2) | 0.575 | – | 0.577 | – | 0.550 | – |

† 점수 경계를 val에서만 맞춘 것 (test는 보지 않음). 나머지는 공식 반올림 `floor(x+0.5)`.
<!-- main-results:end -->

![단계별 val QWK](results/figures/stages.png)

*교재 순서대로 모델을 키울 때의 보정 val QWK (점 = seed, 막대 = 평균, 점선 = 같은 보정을 한 tf-idf).*

![입력 단위 × 특성](results/figures/unit_interaction.png)

*입력 단위 × 특성 (val, BiLSTM, seed 3개 평균 ± 표준편차, 경계 보정 후). 점선은 같은 보정을 한 tf-idf.*

![오류 주입](results/figures/inject.png)

*어법 5점 글 400편에 오류를 k개 넣었을 때 예측의 변화 (seed 3개 평균, 음영 = 최소–최대). 띄어쓰기 오류(왼쪽)에 형태소 모델은 반응하지 않는다.
오른쪽: 같은 띄어쓰기 오류에 대한 구체성 예측. 두 특성을 함께 학습한 글자 모델만 크게 내려간다.*

![채점기 속이기](results/figures/gaming.png)

*구체성 2.5–3.5점 val 글 500편을 사람이라면 점수를 올려 주지 않을 방식으로 바꿨을 때 구체성 예측의 변화 (재학습 없음, 95% 부트스트랩 CI).
왼쪽: 자기 문장 반복. 학습 때 거의 늘 0이던 반복 특징 때문에 원래 모델은 엉뚱하게 움직이고, 특징을 ±5로 자르면(점선) 반복이 점수를 올린다.
오른쪽: 변형별 가장 강한 단계. 회색 = 수작업 특징을 원래 글 값으로 고정해 신경망만 본 것.*

## 과제 질문에 대한 답

| 질문 | 답 | 근거 (보고서) |
|---|---|---|
| RQ1 어법: 모델은 무엇을 보나? | 글자 수준의 띄어쓰기와 철자. 글자·자모 단위가 가장 좋고, 형태소 분석은 띄어쓰기 오류를 가린다. Kiwi 맞춤법 특징 +0.064 | 그림, 부록 표 |
| RQ2 구체성의 신호는? | 주제에 맞는 구체적 사실과 예시(tf-idf의 가장 강한 단서: 역사·지리 용어, 수치, "예를"), 지시문 핵심어를 다루는 정도(Spearman 0.31). 수사·고유명사 개수 같은 일반 특징은 거의 도움이 안 됨 | 부록 표 |
| RQ3 라벨 노이즈보다 큰 차이인가? | 그렇다. 기준선과의 paired bootstrap 구간이 모두 0을 넘고, seed 표준편차(0.003–0.010)는 모델 간 차이보다 훨씬 작다. 채점자가 갈린 글에서 구체성 예측의 81%가 두 채점자 점수 사이에 놓인다 | forest 그림, 부록 표 |
| RQ4 처음 보는 지시문 | 구체성은 지시문마다 다른 어휘에 달려 있다. 지시문 평균 점수는 거의 설명하지 못한다(ICC 0.04). unseen 지시문은 지시문별 QWK에서 아래쪽에 몰리지만, 격차(0.429 → 0.286)는 같은 보정을 한 tf-idf(0.391 → 0.141)보다 작다 (unseen 차이 +0.145 [0.093, 0.200]). 지시문 조건 어텐션은 효과가 없었다 | 지시문별 QWK 그림 |
| RQ5 다중 과제 vs 단일 과제 | 정확도는 같다 (seed 표준편차 이내). 다만 공유 인코더 때문에 띄어쓰기 오류가 구체성 점수까지 깎는다 (글자 모델 −0.155, 구체성만 학습하면 −0.019) | 부록 ablation 표 (S5) |
| RQ6 (우리 질문) 형태소 분석기를 맞춤법 검사기로 쓸 수 있나? 반올림 경계가 중요한가? | 둘 다 그렇다. Kiwi 띄어쓰기 불일치가 어법의 가장 강한 단일 특징(ρ = −0.36). val로 경계를 다시 맞추면 공식 기준선도 +0.108 / +0.114 오른다 | 부록 표, 주 결과 표 |
| RQ7 (우리 질문) 점수를 속일 수 있나? | 구체성은 그렇다: 지시문 핵심어 한 줄 +0.80(핵심어 특징 경유), 다른 지시문의 구체적 문장 3개 +0.52, 문장 순서는 무시. 어법은 학습 때 거의 상수였던 반복 특징을 통해서만 부풀고, 띄어쓰기 교정에는 제대로 오른다 | 채점기 속이기 그림, 부록 표 |

## 교재와의 대응

| 교재 2권 | 구현 | 교재와 바꾼 점 | 효과 (val, 어법 / 구체성) |
|---|---|---|---|
| 1장 신경망 복습 | `aes/layers.py`, `tests/test_gradients.py` | 모든 계층과 전체 모델을 수치 미분(float64)으로 확인 | `pytest -q tests` 28개 통과 |
| 3장 word2vec (CBOW) | `w2v/` (Part 1 그대로), `pretrain_w2v.py` | AES train 글(Kiwi 형태소)로 CBOW를 다시 학습해 임베딩 초기화에 사용 | S1: 미세조정 +0.017 / +0.016, 고정하면 오히려 나쁨 |
| 4장 Embedding 계층 | `Embedding`, `bow` 인코더 | 길이가 다른 글의 마스크 평균, 글자 n-gram에도 적용(fastText식) | S1, S7 (`cngram`) |
| 5–6장 RNN, LSTM | `aes/time_layers.py` | 양방향(글마다 유효 구간만 뒤집기), 마스크, 두 방향을 한 루프로, 망각 게이트 편향 1, 기울기 클리핑, 단어 드롭아웃 | S2: 글자 BiLSTM 0.626 vs 임베딩 가방 0.474 (어법) |
| 7장 seq2seq | 쓰지 않음 | 글 하나 → 점수 둘이라 디코더가 필요 없다. 인코더 부분이 우리 BiLSTM | – |
| 8장 어텐션 | `AttentionPool`, `PromptAttentionPool` | 디코더 은닉 상태 대신 학습하는 질의 벡터; 새로 질의를 지시문 텍스트로 조건화 | S3, S6: 이득 없음 (1 표준편차 미만) |

## 실행

```bash
conda create -n aes python=3.11 && conda activate aes
pip install -r requirements.txt cupy-cuda12x      # GPU가 없으면 cupy는 빼고 numpy로 돈다
pytest -q tests                                   # 수치 미분 기울기 검사, 패딩 불변성, 과제 규칙 검사, 글 변형 (28개)

python prepare.py --data <AI Hub 71818 폴더>      # → data/{train,val,test}.jsonl (공식 분할, seed 42)
python baseline.py                                # 공식 기준선 (과제 표와 같은 숫자)
python cache_tokens.py                            # 단위별 토큰화 캐시
python pretrain_w2v.py --config configs/w2v_morph.yaml   # Part 1의 CBOW로 형태소 임베딩 (CPU 약 3분)
```

최종 모델 (실행 10개 = 두 설정 × seed 5개, GPU에서 실행 하나당 글자 약 15분, 어절 약 5분):

```bash
for s in 0 1 2 3 4; do
  AES_BACKEND=cupy python train.py --config configs/final_char.yaml   --name s7_char__s$s   --set train.seed=$s
  AES_BACKEND=cupy python train.py --config configs/final_eojeol.yaml --name s7_eojeol__s$s --set train.seed=$s
done
python ensemble.py --config configs/ensembles/final.yaml               # val: seed 평균, 경계 맞추기
for d in results/runs/s7_char__s* results/runs/s7_eojeol__s*; do python predict.py --run $d --split test; done
python ensemble.py --config configs/ensembles/final.yaml --split test  # → results/ensembles/final/test_pred.csv
python evaluate.py --pred results/ensembles/final/test_pred.csv --gold data/test.jsonl --ci 1000
```

`AES_BACKEND`를 빼면 같은 코드가 numpy(CPU)로 돈다 (글자 BiLSTM은 CPU에서 에폭당 수 분).
단계별 스윕은 `slurm/manifests/*.txt`(한 줄 = `train.py` 실행 하나)에 그대로 남아 있고, `bash slurm/submit.sh <매니페스트> <동시 작업 수> share`로 다시 낼 수 있다.
결과 표와 그림은 다음으로 다시 만든다:

```bash
python report.py collect                       # results/runs/*/ → results/runs.csv (보정 후 val QWK 포함)
python analysis/ablation_table.py              # 단계별 표
python analysis/select_ensemble.py             # 최종 구성 선택 (val만)
python final_eval.py --reason "..."            # test 1회 평가 → results/test/, results/test_access.md
python report.py final                         # 주 결과 표 (보고서 + 이 README)
AES_BACKEND=cupy python analysis/gaming.py     # 채점기 속이기 개입 실험 (val 500편, 재학습 없음, GPU 약 15분)
python report.py figures                       # 나머지 그림·표 전부 (analysis/ 스크립트를 차례로)
cd report && make tectonic                     # 보고서 PDF
```

모델 선택은 모두 val로 했다. 최종 구성은 `results/selection.md`에 적어 커밋한 뒤 test를 한 번 평가했고,
test 접근은 모두 `results/test_access.md`에 남겼다.

## 구성

```
aes/
├── np.py           # numpy/cupy 백엔드 (교재 common/np.py와 같은 방식)
├── layers.py       # Affine, ReLU, Dropout, Embedding, 마스크 풀링, AttentionPool, PromptAttentionPool, 손실
├── time_layers.py  # TimeLSTM, 마스크를 고려한 양방향 TimeBiLSTM
├── models.py       # 인코더(bow / bilstm / bilstm_attn) + 특성별 헤드(mean / soft), 글자+어절 이중 스트림 모델
├── optimizer.py    # AdamW, 기울기 클리핑
├── trainer.py      # 길이 버킷 배치, 단어 드롭아웃, val 기준 조기 종료
├── tokenize.py     # char / jamo / eojeol / morph_all / morph_content / cngram 단위
├── features.py     # 글 수준 특징 (Kiwi 맞춤법·띄어쓰기, 구체성, 핵심어)
├── decode.py       # 점수 경계 보정 (val에서 맞추고 단조 구간 선형 변환)
├── data.py, vocab.py, pipeline.py, config.py, utils.py
w2v/                # Part 1의 word2vec 구현 (그대로)
prepare.py, evaluate.py, baseline.py   # 공식 파일 (수정 없음, tests/test_rules.py가 확인)
cache_tokens.py → pretrain_w2v.py → train.py → predict.py → ensemble.py → final_eval.py → report.py
configs/            # 실행 하나 = 설정 파일 하나 (+ --set 덮어쓰기); ensembles/는 앙상블 구성
analysis/           # 그림·표 하나 = 스크립트 하나
slurm/              # sbatch 템플릿, 스윕 매니페스트
tests/              # 기울기 검사, 패딩 불변성, 규칙 검사
report/             # NeurIPS 양식 보고서
results/            # 실행별 설정·로그·지표·예측, 표, 그림, test 결과
```

## 한계

- numpy LSTM은 시간 축 python 루프라 느리다. S3–S6은 빠른 어절 단위로만 비교했고, 특성별로 나눈 이중 스트림 모델은 seed 1개만 학습했다.
- 점수 경계는 학습과 지시문이 같은 val에서 맞췄다. 처음 보는 지시문에서는 경계가 덜 맞을 수 있다.
- 처음 보는 지시문의 구체성(0.286)은 여전히 seen(0.429)보다 크게 낮다.
- 구체성 점수는 핵심어 나열이나 문장 반복으로 부풀릴 수 있고, 학습 때 거의 상수였던 특징 하나가 반복된 글에서 모델을 불안정하게 만든다. 점수는 사람의 읽기를 돕는 데 쓰고 대신하지 않는다.
- 구체성 예측은 글 길이에 채점자보다 더 기댄다 (log 길이와 상관 0.34, 정답 0.17; 정답을 통제한 편상관 0.30).
