# OpenShift AI — MoE LoRA 파인튜닝 데모

Qwen3-30B-A3B-Instruct-2507 (MoE, 활성 3B)을 OpenShift AI 에서 LoRA 로 튜닝하고, 어댑터를 S3 에 버전으로 저장한 뒤
서빙 중인 vLLM 에 **재시작 없이** 올려 학습 전/후를 비교합니다. 이어서 도메인 어댑터 여러 개와 라우터로 "MoE 위의 MoE"를 시연합니다.

| 시나리오 | 문서 | 노트북 |
|---|---|---|
| 1. LoRA 학습 → S3 버전(v1, v2) → 런타임 로드 → 전/후 비교 | [docs/1-lora-adaptor-tune.md](docs/1-lora-adaptor-tune.md) | 00 → 04 |
| 2. 멀티 어댑터 + 라우터 (Mixture-of-LoRA-Experts), expert 라우팅 분석 | [docs/2-multi-adapter-moe.md](docs/2-multi-adapter-moe.md) | 05 → 08 |

## 1. 구성

```
notebooks/            워크벤치에서 순서대로 실행 (00 ~ 08)
src/ocp_lora/         노트북이 쓰는 파이썬 패키지
  config.py             환경변수 기반 설정 (S3 Connection 이 AWS_* 주입)
  s3.py llm.py k8s.py   MinIO / vLLM(OpenAI 호환) / 클러스터 헬퍼
  datagen_ocp.py        시나리오 1 데이터 생성 (교사 = base vLLM)
  datagen_multi.py      시나리오 2 데이터 생성 (spider-ko, 쇼핑몰 DB, JSON 역생성, 요약)
  scoring.py            규칙 기반 채점 (형식, 사내 규칙 R1~R5, SQL 실행, JSON 필드, 요약 사실)
  evaluate.py multi.py  전/후 비교, 구성 A~D 비교, 라우터 평가, 부하 테스트
  retention.py          KMMLU 일반 능력 유지 확인
  jobs.py adapters.py   PyTorchJob/Job/InferenceService 정의, 어댑터 버전·로드
training/             train_lora.py (PyTorchJob 안에서 실행), mirror_model.py
serving/              adapter_sync.py (vLLM 사이드카: S3 → /v1/load_lora_adapter)
router/               adapter-router (FastAPI, TF-IDF + LR 분류기)
eval/                 expert_routing.py (GPU Job: MoE 라우터 선택 빈도 수집)
data/                 시드, 사내 규칙, 프롬프트 템플릿, SQL/JSON/요약 생성 재료
manifests/            프로젝트, MinIO, S3 Connection, RBAC, GPU MachineSet, vLLM, 라우터
```

학습·서빙·분석은 모두 클러스터 Job 으로 돌고, 워크벤치는 CPU 만 씁니다.

```
워크벤치(SNO 노드) ──Job/PyTorchJob 생성──▶ GPU 노드 (g6.48xlarge, L4 24GB × 8)
     │                                       ├─ GPU 4장 : 학습 PyTorchJob / expert 분석 Job (번갈아)
     │                                       └─ GPU 4장 : vLLM (TP=4) + adapter-sync 사이드카
     └──── S3 (MinIO): models / datasets / lora-adapters / results
```

## 2. 사전 준비 (클러스터 관리자, 1회)

전제: OpenShift AI 3.x (KServe RawDeployment, Training Operator `Managed`), NVIDIA GPU Operator, `gp3-csi` StorageClass.

검증 환경: RHDP SNO (OpenShift 4.20, RHOAI 3.5.5, 노드 g6.16xlarge) + GPU 워커 g6.48xlarge (L4 × 8). g6e.12xlarge(L40S × 4)도 가능 — §5 의 GPU 변수 참고.

```bash
# 0) (RHDP SNO) 클러스터 기능 활성화 — 스크립트를 먼저 읽고 실행할 것
#    https://github.com/jingggg-wenn/rhoai-sno-setup-guide : scripts/sno-enable-all-features-35.sh, sno-setup-maas-35.sh
#    기본 예제 모델이 SNO 노드의 L4 를 점유하고 있으면 삭제: oc delete project my-first-model

# 1) 프로젝트
oc apply -f manifests/project/project.yaml

# 2) MinIO + S3 Connection (비밀번호는 직접 생성, 저장소에 넣지 않음)
export NAMESPACE=lora-demo MINIO_PASSWORD=$(openssl rand -hex 16)
envsubst '${NAMESPACE} ${MINIO_PASSWORD}' < manifests/minio/minio.yaml      | oc apply -n lora-demo -f -
envsubst '${NAMESPACE} ${MINIO_PASSWORD}' < manifests/minio/connection.yaml | oc apply -n lora-demo -f -
# envsubst 가 없으면 (macOS 기본):
#   for f in minio connection; do sed -e "s/\${NAMESPACE}/$NAMESPACE/g" -e "s/\${MINIO_PASSWORD}/$MINIO_PASSWORD/g" manifests/minio/$f.yaml | oc apply -n lora-demo -f -; done

# 3) GPU 노드 (재고가 없으면 AZ 를 바꿔 다시 실행: us-east-1a/b/c/d/f)
./manifests/machineset/make_gpu_machineset.sh g6.48xlarge us-east-1a l4 | oc apply -f -
oc get nodes -l gpu-type=l4 -w
#    L40S 로 할 때: make_gpu_machineset.sh g6e.12xlarge us-east-1c l40s (1f 는 g6e 미지원)
```

## 3. 워크벤치 만들기

1. OpenShift AI 대시보드 → 프로젝트 `lora-demo` → **Create workbench**
   - 이미지: `PyTorch` 또는 `Jupyter | Data Science` (CPU 로 충분)
   - 크기: Medium 이상, 스토리지 20Gi 이상 (Spider DB 압축 해제에 약 1GB)
   - **Connections: `s3-minio` 연결** → AWS_* 환경변수가 주입됩니다
2. 워크벤치 서비스 계정에 네임스페이스 edit 권한 부여 (관리자, 워크벤치 이름이 `lora-wb` 인 경우):
   ```bash
   sed 's/WORKBENCH/lora-wb/' manifests/rbac/workbench-rbac.yaml | oc apply -f -
   ```
3. 워크벤치 터미널에서:
   ```bash
   git clone <이 저장소 URL>
   cd openshift-lora-tunning-demo
   ```
4. `notebooks/00_setup.ipynb` 부터 순서대로 실행

## 4. 노트북 순서와 소요 시간

| 노트북 | 내용 | 소요 (대략) |
|---|---|---|
| 00_setup | 환경 확인, 버킷, 베이스 모델 미러링(61GB), vLLM 배포 | 40~60분 |
| 01_generate_data | `ocp-helper-ko` 생성 (교사 = base vLLM), S3 저장, 검수 | 20~40분 |
| 02_train | 스모크 테스트 → v1(attention, 300건) → v2(attention+expert, 전체 1 epoch) | 4~5시간 (v2 약 3~4시간) |
| 03_serve_and_load | v1·v2 런타임 로드, 파드 재시작 없음 확인 | 5분 |
| 04_compare | 데모 ①~⑥ 나란히 보기, 평가 120건 채점, judge, KMMLU | 20~30분 |
| 05_multi_data | sql-gen / json-extract / summarize / multi-task / mixed-eval / router 데이터 | 1~2시간 |
| 06_multi_train_serve | 어댑터 4개 학습, `--max-loras=5` 재배포, 라우터 배포 | 3~6시간 |
| 07_multi_compare | T1~T7 데모, 구성 A~D, 라우터 혼동 행렬, KMMLU, 부하 테스트 | 30~60분 |
| 08_expert_routing | 도메인별 expert 선택 히트맵, 어댑터 적용 후 분포 변화 | 30분 |

리허설은 01·05 의 `QUICK = True` 로 데이터 양을 줄여 빠르게 한 바퀴 돌릴 수 있습니다.

## 5. 주요 설정 (환경변수로 덮어쓰기)

| 변수 | 기본값 |
|---|---|
| `DEMO_NAMESPACE` | `lora-demo` |
| `BASE_MODEL_ID` / `BASE_MODEL_PREFIX` | `Qwen/Qwen3-30B-A3B-Instruct-2507` / `qwen3-30b-a3b-instruct-2507` |
| `ISVC_NAME` | `qwen3-moe` |
| `GPU_MEM_UTIL` / `MAX_NUM_SEQS` / `CUDAGRAPH_MAX` | `0.95` / `64` / `64` (L4 에서 KV 캐시 확보용. L40S 면 `0.90` / `256` / `512`) |
| `VLLM_URL` | `http://<ISVC_NAME>-predictor.<ns>.svc.cluster.local:8080` (KServe headless 서비스라 컨테이너 포트로 직접 호출) |
| `GPU_NODE_LABEL` | `gpu-type=l4` |
| `TRAIN_GPUS` / `SERVE_TP` / `ANALYSIS_GPUS` | `4` / `4` / `4` (L4 24GB 기준. L40S × 4 노드면 `2` / `2` / `2` + `GPU_NODE_LABEL=gpu-type=l40s`) |
| `VLLM_IMAGE`, `TRAINING_IMAGE`, `PYTHON_IMAGE` | RHOAI 3.5 기준 digest ([config.py](src/ocp_lora/config.py)) |

## 6. 문제 해결

| 증상 | 원인 / 조치 |
|---|---|
| MinIO `ImagePullBackOff` (unauthorized) | `quay.io/minio/minio` 공개 배포 중단 → 저장소의 `minio.yaml` 은 `docker.io/bitnamilegacy/minio` 사용 |
| vLLM 호출이 connection refused | predictor 서비스가 headless (`rawDeploymentServiceConfig: Headless`) → `:8080` 으로 호출 |
| GPU Machine 이 `Failed` (InsufficientInstanceCapacity) | GPU 재고 부족 → 다른 AZ 로 MachineSet 재생성 |
| vLLM `No available memory for the cache blocks` | GPU 메모리 부족 → `CUDAGRAPH_MAX`·`MAX_NUM_SEQS` 를 낮추거나 `GPU_MEM_UTIL` 을 올림 |
| `envsubst: command not found` (macOS) | 2) 의 sed 대안 사용 |

## 7. 데이터 출처와 라이선스

| 데이터 | 용도 | 라이선스 |
|---|---|---|
| 자체 시드 + 교사(base) 생성 데이터 | 학습·평가 | 자체 |
| [huggingface-KREW/spider-ko](https://huggingface.co/datasets/huggingface-KREW/spider-ko) | sql-gen 학습·평가 | CC BY-SA 4.0 |
| Spider SQLite DB ([HAL-9001/spider-databases](https://huggingface.co/datasets/HAL-9001/spider-databases) 재배포본, sha256 검증) | SQL 실행 채점 | CC BY-SA 4.0 |
| [HAERAE-HUB/KMMLU](https://huggingface.co/datasets/HAERAE-HUB/KMMLU) | 일반 능력 유지 평가 전용 (학습에 쓰지 않음) | CC BY-ND 4.0 |
| Qwen3-30B-A3B-Instruct-2507 | 베이스 모델 | Apache 2.0 |

## 8. 정리

```bash
oc delete inferenceservice,pytorchjob,job,deployment -n lora-demo --all
oc scale machineset -n openshift-machine-api <gpu-machineset> --replicas=0
```
