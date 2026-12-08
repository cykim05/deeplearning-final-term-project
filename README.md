# 한국어 서술형 글 자동 채점: 어법과 구체성 (Part 2)

숭실대학교 딥러닝(2026-2) 기말 프로젝트. 과제 명세: [ssuai/toy_aes](https://github.com/ssuai/toy_aes).
[Part 1: 한국어 word2vec](https://github.com/cykim05/korean_word2vec)에서 numpy로 구현한 CBOW를 이어받아,
《밑바닥부터 시작하는 딥러닝 2》의 계층(4장 임베딩 → 6장 LSTM → 8장 어텐션)을 단계적으로 쌓아
학생 글의 **어법의 적절성**(`expression_2`)과 **설명의 구체성**(`content_2`)을 예측한다.

> 작업 중이다. 결과와 보고서는 실험이 끝나면 채운다.

## 실행

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # GPU를 쓰려면 cupy-cuda12x도 설치
pytest -q tests                            # 수치 미분 기울기 검사, 과제 규칙 검사

python prepare.py --data <AI Hub 71818 폴더>   # → data/{train,val,test}.jsonl (공식 분할, seed 42)
python baseline.py                         # 공식 기준선
python cache_tokens.py                     # 토큰화 캐시
python train.py --config configs/bilstm_attn.yaml            # CPU (numpy)
AES_BACKEND=cupy python train.py --config configs/bilstm_attn.yaml   # GPU (cupy)
python predict.py --run results/runs/bilstm_attn_char --split test
python evaluate.py --pred results/runs/bilstm_attn_char/pred_test.csv --gold data/test.jsonl --ci 1000
```

## 구성

```
aes/
├── np.py           # numpy/cupy 백엔드 (교재 common/np.py와 같은 방식)
├── layers.py       # Affine, ReLU, Dropout, Embedding, 마스크 풀링, AttentionPool, 손실
├── time_layers.py  # TimeLSTM, 마스크를 고려한 TimeBiLSTM
├── models.py       # 인코더(bow / bilstm / bilstm_attn) + 특성별 헤드(mean / soft)
├── optimizer.py    # AdamW, 기울기 클리핑
├── trainer.py      # 길이 버킷 배치, val QWK 조기 종료
├── tokenize.py     # char / jamo / eojeol / morph 단위
├── features.py     # 글 수준 수작업 특징
├── data.py, vocab.py, pipeline.py, config.py, utils.py
w2v/                # Part 1의 word2vec 구현 (그대로)
prepare.py, evaluate.py, baseline.py   # 공식 파일 (수정 없음, tests/test_rules.py가 확인)
cache_tokens.py → pretrain_w2v.py → train.py → predict.py → report.py
configs/            # 실행 하나 = 설정 파일 하나 (+ --set 덮어쓰기)
slurm/              # sbatch 템플릿, 스윕 매니페스트
tests/              # 기울기 검사, 패딩 불변성, 규칙 검사
report/             # NeurIPS 양식 보고서
results/            # 실행별 설정·로그·지표·예측
```
