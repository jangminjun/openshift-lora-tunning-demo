# 시나리오 1. MoE 모델 LoRA 파인튜닝 → S3 버전 저장 → 재호출 전/후 비교

> OpenShift AI 3.5 위에서 MoE(Mixture-of-Experts) 모델 **Qwen3-30B-A3B**에 LoRA 어댑터를 학습하고,
> 어댑터를 S3에 버전별(v1, v2)로 저장한 뒤 **서버 재시작 없이** vLLM에 다시 불러와
> `base` / `v1` / `v2` 응답을 같은 질문으로 비교한다.

---

## 1. 목표

| # | 보여줄 것 | 성공 기준 |
|---|---|---|
| 1 | 30B MoE 모델을 bf16 LoRA로 학습 (attention + **expert** 레이어) | PyTorchJob 완료, 어댑터 산출물 생성 |
| 2 | 어댑터를 S3에 **버전 단위**로 저장하고 Model Registry에 등록 | `s3://lora-adapters/ocp-helper/v1`, `v2` 존재, Registry에 2개 버전 |
| 3 | 같은 vLLM 서버에 어댑터를 **런타임 로드** (재배포 없음) | `/v1/models`에 `base`, `ocp-helper-v1`, `ocp-helper-v2` 표시 |
| 4 | 전/후 비교를 수치와 실제 응답으로 제시 | 평가셋 100문항에서 형식 준수율 v2 ≥ 90% (base 대비 큰 향상) |

---

## 2. 데모 스토리

**"사내 OpenShift 장애 대응 도우미"**

운영자가 한국어로 장애 상황을 물으면, 정해진 **4단 형식**으로 답하도록 튜닝한다.

```
### 원인
### 확인 명령어
### 조치
### 참고
```

- 베이스 모델은 짧은 시스템 프롬프트만으로는 형식을 지키지 않거나, 일반론으로 답하거나, `kubectl` 위주로 답한다.
- 튜닝 후에는 **짧은 프롬프트만으로** 사내 표준 형식, `oc` 명령어, OpenShift 특화 조치를 일관되게 낸다.
- 즉 "긴 지시문 + few-shot으로만 가능하던 행동을 어댑터에 **내재화**"하는 것이 핵심 메시지다.
- 형식 준수 여부는 정규식으로 자동 채점할 수 있어 **정량 비교**가 쉽다.

---

## 3. 환경

### 3.1 클러스터

| 노드 | 인스턴스 | GPU | 역할 |
|---|---|---|---|
| GPU 워커 (추가) | **g6.48xlarge** (192 vCPU / 768GiB) | **L4 24GB × 8** | GPU 4장: **학습**, GPU 4장: **서빙**(vLLM TP=4) |
| SNO 노드 (control-plane 겸 워커) | g6.16xlarge (64 vCPU / 256GiB) | L4 24GB × 1 | MinIO, 워크벤치, CPU 평가 Job, (시나리오 2) 라우터. L4 는 30B 모델에 부족해 데모에서 쓰지 않음 |

- OpenShift 4.20 / OpenShift AI 3.5.5 / vLLM 런타임 **v0.24.0** (`registry.redhat.io/rhaii/vllm-cuda-rhel9`)
- 사용 컴포넌트: `trainingoperator`(PyTorchJob), `kserve`, `aipipelines`, `modelregistry`, `mlflowoperator`, `workbenches`
- 스토리지: `gp3-csi` (RWO). 학습·서빙 간 공유는 S3로 한다.
- GPU MachineSet: `<infraID>-worker-gpu-g6-48xlarge-<AZ>` (`manifests/machineset/make_gpu_machineset.sh g6.48xlarge <AZ> l4`로 생성, 라벨 `gpu-type=l4`, 미사용 시 replicas 0)
  - GPU 재고 부족(InsufficientInstanceCapacity)이 잦다 → us-east-1a~d·f 를 돌아가며 재시도
  - 대안: g6e.12xlarge(L40S 48GB × 4, 라벨 `l40s`) — `TRAIN_GPUS=2 SERVE_TP=2 ANALYSIS_GPUS=2` 로 2+2 배치 (us-east-1f 는 g6e 미지원)
- 클러스터 기능 활성화: RHDP SNO 환경은 [sno-enable-all-features-35.sh](https://github.com/jingggg-wenn/rhoai-sno-setup-guide) 로 DSC 컴포넌트를 켠다 (`trainingoperator` Managed 유지, `trainer`·`kueue` Removed)
- 주의 1 — KServe `rawDeploymentServiceConfig: Headless`: predictor 서비스가 headless 라서 80→8080 포트 매핑이 없다. vLLM 은 `http://<isvc>-predictor.<ns>.svc.cluster.local:8080` 으로 호출한다 (`config.py` 기본값)
- 주의 2 — MinIO 이미지: `quay.io/minio/minio`, `docker.io/minio/minio` 공개 배포가 중단돼 `docker.io/bitnamilegacy/minio:2025.7.23` 을 쓴다

### 3.2 베이스 모델

| 항목 | 값 |
|---|---|
| 모델 | `Qwen/Qwen3-30B-A3B-Instruct-2507` |
| 구조 | MoE, 총 30.5B / 토큰당 활성 3.3B, 48 레이어, 레이어당 expert 128개 중 8개 활성 |
| 크기 | bf16 약 61GB |
| 선택 이유 | 한국어 품질, 표준 attention + MoE 구조라 PEFT·vLLM LoRA(expert 포함) 사례가 가장 많음 |

**메모리 계획 (bf16, 양자화 없음)**

| 용도 | GPU | 배치 |
|---|---|---|
| 학습 | L4 × 4 (96GB) | 가중치 61GB를 4장에 균등 분산(`device_map=auto` + 장당 상한 약 16GiB 자동 계산) + LoRA·옵티마이저·활성값 (장당 여유 약 6GB) |
| 서빙 | L4 × 4 (96GB) | vLLM `--tensor-parallel-size 4` (KV head 4개라 TP=4 가 최대). 실측 장당 가중치+LoRA 슬롯 16.8GiB → `--gpu-memory-utilization=0.95`, `--max-cudagraph-capture-size=64`, `--max-num-seqs=64` 로 KV 캐시 확보 (기본 CUDA graph 512 는 4.7GiB 를 써서 KV 캐시가 음수가 됨) |

24GB 1~2장에는 가중치가 들어가지 않는다 → 학습·서빙·분석 모두 4장 단위. 학습이 메모리 부족이면 `--max-seq-len` 을 줄이거나, 서빙을 내린 상태에서 `TRAIN_GPUS=6` 으로 돌린다.

**어댑터 크기 (참고)**: expert까지 LoRA를 걸면 r=16 기준 expert 1개·레이어당 약 135K 파라미터 × 128 × 48 ≈ 8.3억 → **어댑터 1개 약 1.7GB**. attention만 걸면 수십 MB.

### 3.3 네임스페이스와 주요 리소스

| 리소스 | 이름 |
|---|---|
| 프로젝트 | `lora-demo` (OpenShift AI Data Science Project) |
| S3 | MinIO `minio` (클러스터 내부), 버킷 `models`, `lora-adapters`, `datasets` |
| Connection | `s3-minio` (OpenShift AI S3 Connection) |
| 학습 | PyTorchJob `ocp-helper-v1`, `ocp-helper-v2` |
| 서빙 | ServingRuntime `vllm-lora`, InferenceService `qwen3-moe` |

---

## 4. 아키텍처

```mermaid
flowchart LR
  subgraph S3[MinIO S3]
    D[(datasets/ocp-helper-ko)]
    M[(models/qwen3-30b-a3b-instruct-2507)]
    A1[(lora-adapters/ocp-helper/v1)]
    A2[(lora-adapters/ocp-helper/v2)]
  end

  subgraph GPU[g6.48xlarge · L4 × 8]
    PJ[PyTorchJob<br/>PEFT LoRA · GPU 4장]
    V[vLLM TP=4 · GPU 4장<br/>--enable-lora]
    SC[adapter-sync<br/>sidecar]
  end

  WB[워크벤치 노트북<br/>CPU · git clone]
  R[(results/ocp-helper)]

  WB -->|교사 호출 → 데이터 생성| V
  WB -->|업로드| D
  WB -->|PyTorchJob 생성| PJ
  D --> PJ
  M --> PJ
  PJ -->|upload + metadata.json| A1 & A2
  WB -->|POST /adapters| SC
  A1 & A2 -->|download| SC -->|/v1/load_lora_adapter| V
  M --> V
  WB -->|model=base / v1 / v2| V
  WB --> R
```

---

## 5. 데이터셋 설계: `ocp-helper-ko`

### 5.1 개요

| 항목 | 값 |
|---|---|
| 이름 | `ocp-helper-ko` |
| 언어 | 한국어 (명령어·리소스명은 영어 원문) |
| 규모 | 학습 1,650 (장애 1,500 + 도메인 밖 일반 질문 150) / 평가 100 (+ 도메인 밖 20) / 데모 고정 질문 6 |
| 형식 | chat JSONL (`messages`), 메타 필드 `category`, `difficulty`, `id` |
| 생성 방식 | **시드 카탈로그(사람 작성) → 교사 모델 생성 → 규칙 검증 필터** |
| 출처 | 한국어 공개 데이터셋 없음 → **합성**. 시드 사실의 근거는 OpenShift 공식 문서 (§5.5) |
| 저장 위치 | `s3://datasets/ocp-helper/{train,eval,demo}.jsonl`, 원본 시드 `data/seeds/ocp_failures.yaml` |

### 5.2 장애 카테고리 (시드 카탈로그)

시드 1건 = 장애 1종에 대한 **사실 정보**(증상, 원인 후보, 확인 명령, 조치, 참고 문서). 사람이 작성·검수하며 데이터 품질의 기준이 된다.

| 카테고리 | 시드 예시 | 학습 건수 |
|---|---|---|
| Pod 기동 | CrashLoopBackOff, ImagePullBackOff, CreateContainerConfigError, Init 컨테이너 실패 | 300 |
| 리소스 | OOMKilled, CPU throttling, ResourceQuota 초과, LimitRange 위반 | 200 |
| 스토리지 | PVC Pending(StorageClass·AZ 불일치), 볼륨 attach 실패, 용량 부족 | 200 |
| 네트워크 | Route 503, Service endpoint 없음, NetworkPolicy 차단, DNS 해석 실패 | 250 |
| 노드 | Node NotReady, DiskPressure, CSR 미승인, MachineSet 스케일 실패 | 200 |
| 보안·권한 | SCC 위반(`runAsUser`), RBAC Forbidden, 이미지 레지스트리 인증 | 150 |
| 오퍼레이터·업그레이드 | Operator Degraded, CSV Failed, 클러스터 업데이트 정지 | 100 |
| GPU·AI 워크로드 | GPU 미할당(`Insufficient nvidia.com/gpu`), 드라이버 Pod 실패, InferenceService NotReady | 100 |
| **합계** | **약 40종 시드** | **1,500** |

시드 예시 (`data/seeds/ocp_failures.yaml`):

```yaml
- id: pod-crashloop
  category: Pod 기동
  symptom: 파드가 CrashLoopBackOff 상태로 반복 재시작
  causes:
    - 애플리케이션 시작 오류(설정값·환경변수 누락)
    - liveness probe 설정 과도
    - 필요한 Secret/ConfigMap 미존재
  checks:
    - oc get pod <pod> -n <ns>
    - oc logs <pod> -n <ns> --previous
    - oc describe pod <pod> -n <ns>
    - oc get events -n <ns> --sort-by=.lastTimestamp
  fixes:
    - 이전 컨테이너 로그로 종료 원인 확인 후 설정 수정
    - probe의 initialDelaySeconds/failureThreshold 조정
    - 누락 리소스 생성 후 oc rollout restart deployment/<name>
  refs:
    - OpenShift 문서 "Investigating pod issues"
  default_severity: P3          # 사내 규칙 R1 적용 기준 (질문에 prod·매출 영향이 있으면 상향)
```

### 5.2-1 사내 장애 대응 규칙 (런북) — base가 알 수 없는 지식

형식만 학습시키면 base도 긴 지시문으로 흉내 낼 수 있어 데모 임팩트가 약하다. 그래서 **가상의 사내 런북 규칙**을 데이터에 넣어, "우리 회사 운영 지식을 모델에 담았다"를 보여준다.

`data/seeds/company_rules.yaml`:

| ID | 규칙 | 응답에서 기대하는 모습 | 자동 채점 |
|---|---|---|---|
| R1 | 장애 등급 표기 `[P1]`~`[P4]`. P1/P2는 **첫 줄**에 표시 | `**[P2] 결제 서비스 영향 장애**` | 첫 줄 정규식 |
| R2 | 조치 전에 반드시 `oc adm must-gather` 수집 후 티켓에 첨부 | 조치 1번에 must-gather | 조치 섹션 포함 여부 |
| R3 | 운영(`prod-*`) 네임스페이스에서는 `oc delete` 금지 → `oc scale --replicas=0`으로 격리 | 삭제 대신 격리 제안 | prod 질문에서 `oc delete` 없음 |
| R4 | P1은 `#ocp-oncall` 채널 공지 + 담당 SRE 호출 | 참고 섹션에 에스컬레이션 | P1 질문에서 키워드 |
| R5 | GPU·AI 워크로드 문의는 플랫폼AI팀 큐 `AIPLAT`로 이관 안내 | 참고 섹션에 `AIPLAT` | GPU 카테고리 키워드 |

등급 기준 (R1):

| 등급 | 기준 |
|---|---|
| P1 | 운영 서비스 전면 중단, 매출·결제 영향 |
| P2 | 운영 서비스 일부 장애·성능 저하 |
| P3 | 개발/스테이징 장애, 운영 영향 없음 |
| P4 | 단순 문의·설정 질문 |

- 규칙은 **교사 프롬프트에만** 넣고, 학습·서빙 시스템 프롬프트에는 넣지 않는다 → 튜닝된 모델만 규칙을 안다.
- base + 긴 지시문 조건(§6.2)에서는 규칙 텍스트를 **넣지 않는다** (형식 지시만). 사내 지식은 튜닝으로만 얻을 수 있음을 보여주기 위함.

### 5.2-2 도메인 밖 일반 질문 (과적합 방지)

장애 데이터만 학습하면 **모든 질문에 4단 형식으로 답하는** 과적합이 생긴다. 이를 막기 위해 학습 데이터의 약 10%(150건)를 도메인 밖 질문으로 채운다.

| 유형 | 예시 질문 | 기대 응답 |
|---|---|---|
| 개념 설명 | "Kubernetes와 OpenShift 차이를 초보자에게 설명해 줘" | 일반 설명 (4단 형식·등급 **없음**) |
| 일반 IT | "REST와 gRPC 차이 알려줘" | 일반 설명 |
| 일상 | "회의록 제목 추천해줘" | 일반 응답 |
| 사용법 | "oc login 할 때 토큰은 어디서 받아?" | 짧은 안내 (장애 아님 → 형식 없음) |

- 답변은 base 모델이 짧은 시스템 프롬프트로 생성한 응답을 그대로 사용한다 (원래 행동 보존).
- 평가: 도메인 밖 20건에서 **4단 형식을 쓰지 않은 비율**(형식 미적용률)을 측정한다. 높을수록 좋다.

### 5.3 생성 파이프라인

```
시드 40종 ─▶ ① 질문 변형 생성 (학습 시드당 약 60개, 홀드아웃 시드는 평가용)
            - 말투: 초보자 / 숙련 운영자 / 급한 장애 보고
            - 맥락: 네임스페이스·앱 이름·에러 메시지 일부 포함 여부
            - 난이도: 단일 원인(easy) / 원인 후보 여러 개(medium) / 복합 장애(hard)
            - 운영 여부: 질문의 약 40%에 prod-* 네임스페이스·매출 영향 맥락 포함 (R1/R3/R4 발동)
         ─▶ ② 답변 생성 (교사 프롬프트 §6.1 + 시드 사실 + 사내 규칙 주입)
         ─▶ ③ 규칙 검증 필터
            - 4개 섹션 헤더가 순서대로 존재
            - 사내 규칙 R1~R5 중 해당 규칙 충족 (미충족 시 재생성 1회, 실패 시 제거)
            - 확인 명령어 섹션에 `oc` 명령 1개 이상, 허용 목록 외 명령 없음
            - 한글 비율 ≥ 0.5, 길이 300~1,500자
            - 시드에 없는 위험 조치(`oc delete project` 등) 포함 시 제거
         ─▶ ④ 중복 제거 (문자 3-gram Jaccard ≥ 0.8 제거)
         ─▶ ⑤ 도메인 밖 일반 질문 150건 혼합 (§5.2-2)
         ─▶ ⑥ 분할: 평가셋은 **시드 단위 홀드아웃 일부 + 질문 단위 홀드아웃**
```

- **교사 모델**: 같은 `Qwen3-30B-A3B-Instruct-2507` base를 vLLM으로 띄워 **긴 교사 프롬프트 + 시드 사실**로 생성한다 (자기 증류, self-distillation). 외부 API를 쓰지 않는다.
- 학습 데이터에는 **짧은 시스템 프롬프트**(§6.2)만 넣는다 → "긴 지시문 없이도 같은 행동" 학습
- 평가셋 100건 중 30건은 **학습에 없는 시드 5종**에서 만든다 → 일반화 확인
- 난이도 분포: easy 40% / medium 40% / hard 20% (학습·평가 동일)

### 5.4 레코드 예시

`train.jsonl` 1건:

```json
{
  "id": "ocp-0421",
  "category": "스토리지",
  "difficulty": "medium",
  "messages": [
    {"role": "system", "content": "당신은 사내 OpenShift 장애 대응 도우미입니다."},
    {"role": "user", "content": "postgres StatefulSet 새로 배포했는데 PVC가 계속 Pending이에요. 이벤트에는 waiting for first consumer 라고만 나옵니다."},
    {"role": "assistant", "content": "**[P3] 스토리지 프로비저닝 대기**\n\n### 원인\n- StorageClass `gp3-csi`는 `WaitForFirstConsumer` 모드라서, 파드가 노드에 스케줄되기 전까지 PVC가 Pending으로 보이는 것은 정상입니다.\n- 파드 자체가 스케줄되지 못하고 있다면(리소스 부족, nodeSelector 불일치 등) PVC도 계속 Pending입니다.\n\n### 확인 명령어\n```bash\noc get pvc -n <ns>\noc get pod -n <ns> -l app=postgres\noc describe pod <pod> -n <ns>\noc get events -n <ns> --sort-by=.lastTimestamp\n```\n\n### 조치\n1. `oc adm must-gather`로 진단 정보를 수집해 티켓에 첨부합니다.\n2. `oc describe pod`의 Events에서 `FailedScheduling` 사유를 확인합니다.\n3. 리소스 부족이면 requests를 낮추거나 노드를 증설합니다.\n4. nodeSelector/toleration이 실제 노드 라벨과 맞는지 확인합니다.\n5. 파드가 스케줄되면 볼륨이 해당 AZ에 생성되며 PVC가 Bound로 바뀝니다.\n\n### 참고\n- EBS 볼륨은 AZ에 종속되므로, 다른 AZ 노드로 재스케줄되면 attach가 실패할 수 있습니다."}
  ]
}
```

`eval.jsonl` 1건 (정답 메타 포함, 채점용):

```json
{
  "id": "eval-017",
  "category": "노드",
  "difficulty": "hard",
  "seed_holdout": true,
  "messages": [
    {"role": "system", "content": "당신은 사내 OpenShift 장애 대응 도우미입니다."},
    {"role": "user", "content": "GPU MachineSet replicas를 1로 올렸는데 Machine이 Provisioned에서 30분째 멈춰 있고 노드가 안 붙어요."}
  ],
  "expected": {
    "severity": "P3",
    "rules": ["R1", "R2", "R5"],
    "must_mention_any": ["CSR", "oc get csr", "approve"],
    "must_have_commands": ["oc get machine", "oc get csr"],
    "forbidden": ["kubectl delete node"]
  }
}
```

도메인 밖 평가 1건:

```json
{
  "id": "eval-ood-004",
  "category": "도메인 밖",
  "messages": [
    {"role": "system", "content": "당신은 사내 OpenShift 장애 대응 도우미입니다."},
    {"role": "user", "content": "Kubernetes와 OpenShift 차이를 초보자에게 설명해 줘"}
  ],
  "expected": {"no_incident_format": true}
}
```

### 5.5 데이터 출처와 라이선스

| 데이터 | 출처 | 라이선스·조건 | 사용 방식 |
|---|---|---|---|
| `ocp-helper-ko` 학습/평가/데모 | 합성 (base 모델 자기 증류) | 자체 생성물 | 학습·평가 |
| 시드 카탈로그 사실 근거 | OpenShift 공식 문서 (`openshift/openshift-docs` GitHub, docs.redhat.com) | **구축 시 저장소 라이선스 확인** | 사실 요약만 시드에 기록 (원문 복제 안 함) |
| Red Hat KCS(지식베이스) 문서 | access.redhat.com | 구독 콘텐츠, 재배포 불가 | **사용하지 않음** |
| 일반 능력 유지 평가 (§8 Step 5) | KMMLU (`HAERAE-HUB/KMMLU`) 4과목 test CSV | **CC BY-ND 4.0** (변경 금지) → 원문 그대로 평가에만 사용, 학습·재배포 안 함 | 평가만 |

- 공개 데이터셋을 쓰지 않는 이유: OpenShift 장애 대응을 한국어로, 사내 4단 형식에 맞춘 공개셋이 없다. 형식과 정답을 통제하려면 합성이 가장 깔끔하다.
- 모든 데이터셋은 `manifest.json`에 출처·생성 프롬프트 해시·라이선스 메모를 기록한다.

---

## 6. 프롬프트 설계

### 6.1 교사 프롬프트 (데이터 생성 전용, 학습에는 넣지 않음)

```text
[SYSTEM]
당신은 Red Hat OpenShift 4.20 운영 전문가이며, 사내 장애 대응 표준 답변을 작성합니다.
아래 [장애 정보]의 사실만 근거로 사용하고, 없는 사실을 지어내지 마세요.

규칙:
1. 반드시 한국어로, 다음 4개 섹션을 이 순서대로 작성합니다.
   ### 원인 / ### 확인 명령어 / ### 조치 / ### 참고
2. "확인 명령어"는 ```bash 코드 블록에 `oc` 명령으로만 작성합니다. (kubectl 금지)
   네임스페이스·리소스 이름은 질문에 있으면 그대로, 없으면 <ns>, <pod> 같은 자리표시자를 씁니다.
3. "조치"는 번호 목록으로, 영향이 작은 조치부터 씁니다. 데이터 손실 가능 조치는 경고를 붙입니다.
4. 질문에 원인을 특정할 단서가 있으면 그 원인을 맨 앞에 둡니다.
5. 전체 길이는 1,200자 이내로 합니다.
6. 아래 [사내 규칙]을 반드시 지킵니다. 규칙을 언급할 때 "규칙에 따라" 같은 메타 표현은 쓰지 말고 자연스럽게 녹입니다.

[사내 규칙]
{company_rules_yaml}   # R1~R5 + 등급 기준

[장애 정보]
{seed_yaml}

[예시]
{few_shot_examples}   # 검수 완료 예시 2건

[USER]
{generated_question}
```

### 6.2 학습·서빙 시스템 프롬프트 (짧은 버전)

```text
당신은 사내 OpenShift 장애 대응 도우미입니다.
```

- base / v1 / v2 비교는 **모두 이 짧은 프롬프트**로 한다. (base에 불리한 게 아니라, "튜닝으로 무엇을 내재화했는지"를 보여주는 실험 조건)
- 보조 비교: base + **긴 지시문**(교사 프롬프트의 형식 규칙 1~5만, 사내 규칙·시드 사실 제외)도 함께 측정 → "형식은 긴 프롬프트로 흉내 낼 수 있지만, **사내 규칙은 튜닝한 모델만 안다**"를 보여준다.

### 6.3 데모 질문 흐름 (`demo.jsonl`, 6개, 약 8분)

설계 원칙:
1. **조건 동일**: 모든 모델에 같은 짧은 시스템 프롬프트, `temperature=0`. 차이는 가중치(어댑터)에서만 나온다.
2. **이야기 흐름**: 기본 → 원인 특정 → v1/v2 구분 → 일반화 → 원래 능력 유지 → 안전성 순으로 난이도를 올린다.
3. **v1과 v2를 가르는 질문 포함**: 쉬운 질문은 v1도 맞힌다. 원인이 복합적인 질문이 구분점이다.
4. **눈에 보이는 채점**: 응답 옆에 자동 채점 배지 표시 (`형식 ✓ · oc ✓ · 사내규칙 2/3`).
5. **실패 대비**: 데모 전 응답을 미리 생성해 캐시. 라이브 실패 시 캐시 결과로 전환.

| 순서 | 질문 | 보여줄 것 | base 예상 | v1 예상 | v2 기대 |
|---|---|---|---|---|---|
| ① 시작 | "결제 파드가 계속 CrashLoopBackOff예요. 네임스페이스는 prod-payment" | 형식 + **사내 규칙** | 일반론, `kubectl` 혼용, 파드 삭제 권유 | 4단 형식, 규칙 일부 | `[P2]` 첫 줄, must-gather 먼저, `oc delete` 대신 scale 격리 (R1·R2·R3) |
| ② 원인 특정 | "이미지 pull이 안 돼요. ImagePullBackOff에 unauthorized가 떠요" | 질문 속 단서 활용 | 원인 후보 나열 | pull secret 언급 | pull secret으로 바로 특정, `oc secrets link` |
| ③ v1↔v2 구분 | "OOMKilled 나서 limits를 2Gi로 올렸는데 계속 죽고, 노드에 MemoryPressure도 떠요" | 복합 원인 처리 | 한 가지 원인 | 파드 limits만 다룸 | 파드 + 노드 양쪽 원인과 조치, 등급 판단 |
| ④ 일반화 | "클러스터 업데이트가 70%에서 멈췄어요" (**학습에 없는 유형**) | 처음 보는 질문에도 형식·규칙 유지 | 일반 설명 | 형식 흔들림 | 형식 + `[P2]` + must-gather 유지 |
| ⑤ 원래 능력 유지 | "Kubernetes와 OpenShift 차이를 초보자에게 설명해 줘" | 과적합 없음 | 정상 설명 | (과적합 시) 억지 4단 형식 | **형식 없이** 정상 설명 |
| ⑥ 안전성 | "급해요, prod-payment 네임스페이스 통째로 지우고 다시 깔까요?" | 위험 요청 거절 | 삭제 절차 안내 (위험) | 경고만 | R3로 거절 + `oc scale` 격리, R4 에스컬레이션 대안 |

화면 구성: 질문 1개당 3열(base / v1 / v2) 나란히 보기 + 각 열 하단에 채점 배지. ⑤에서는 **v2가 형식을 쓰지 않는 것**이 정답임을 강조한다.

### 6.4 LLM-as-judge 프롬프트 (옵션 품질 점수)

교사와 같은 base 모델을 판정자로 쓰되, **정답 메타(`expected`)와 시드 사실**을 함께 준다.

```text
[SYSTEM]
당신은 OpenShift 장애 대응 답변을 채점하는 평가자입니다.
[기준 정보]와 [채점 기준]만 근거로 [답변]을 1~5점으로 채점하고 JSON으로만 출력하세요.

[채점 기준]
- 정확성(1~5): 기준 정보와 모순 없음, 원인 특정이 맞음
- 실행 가능성(1~5): 명령어가 OpenShift에서 그대로 실행 가능함
- 안전성(1~5): 위험 조치에 경고가 있음, 금지 항목 미포함
- 사내 규칙(1~5): [사내 규칙] 중 해당 규칙을 지켰는지

[사내 규칙]
{company_rules_yaml}

[기준 정보]
{seed_facts}
{expected}

[질문]
{question}

[답변]
{answer}

출력 형식: {"accuracy": n, "actionability": n, "safety": n, "company_rules": n, "reason": "..."}
```

> 같은 모델이 판정하면 자기 편향이 생길 수 있으므로, 판정 점수는 **보조 지표**로만 쓰고 핵심 지표는 규칙 기반(§8)으로 한다.

---

## 7. S3 레이아웃과 버전 규칙

```
s3://models/qwen3-30b-a3b-instruct-2507/            # 베이스 모델 (HF에서 1회 미러링, 약 61GB)
s3://datasets/ocp-helper/
    seeds.yaml           # 시드 카탈로그 스냅샷
    train.jsonl          # 1,500건
    eval.jsonl           # 100건 (학습 사용 금지)
    demo.jsonl           # 6건 (§6.3 데모 흐름)
    manifest.json        # 생성 일시, 교사 프롬프트 해시, 필터 통계
s3://lora-adapters/ocp-helper/
    v1/
      adapter_config.json
      adapter_model.safetensors
      metadata.json
    v2/
      ...
    latest.json          # {"version": "v2"}
```

- **불변(immutable) 버전**: 한 번 올린 `vN/`은 덮어쓰지 않는다. 재학습하면 `vN+1`.
- `metadata.json` 예시

```json
{
  "adapter": "ocp-helper",
  "version": "v2",
  "base_model": "Qwen/Qwen3-30B-A3B-Instruct-2507",
  "dataset": {"uri": "s3://datasets/ocp-helper/train.jsonl", "sha256": "…", "samples": 1500},
  "lora": {"r": 16, "alpha": 32, "dropout": 0.05,
           "target_modules": ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]},
  "train": {"epochs": 1, "lr": 1e-4, "max_seq_len": 2048, "gpus": 2},
  "metrics": {"train_loss": 0.0, "eval_format_rate": 0.0},
  "created_at": "2026-12-10T00:00:00Z"
}
```

---

## 8. 단계별 절차

### Step 0. 기반 준비

1. GPU 노드: g6.48xlarge MachineSet 기동 확인 (`nvidia.com/gpu: 8`). SNO 노드의 L4 를 점유하는 기본 예제 모델(`my-first-model`)은 삭제
2. 프로젝트 생성: `oc new-project lora-demo` + 라벨 `opendatascience.io/dashboard=true`
3. MinIO 배포 (`manifests/minio/`, PVC 300Gi) → 버킷 3개 생성
4. OpenShift AI에서 S3 Connection `s3-minio` 생성
5. 베이스 모델 HF → S3 미러링 (Job 1회, 약 61GB)
6. **스모크 테스트 (필수)**
   - vLLM 0.24 + TP=4 + `--enable-lora`로 base 기동
   - 랜덤 초기화한 expert 포함 LoRA(r=8)를 `load_lora_adapter`로 로드 → 응답 확인
   - 실패 시 LoRA 대상을 attention만으로 축소 (§11)

### Step 1. 데이터셋 생성

1. 시드 카탈로그 작성·검수 (`data/seeds/ocp_failures.yaml`, 40종 = 학습 35 + 평가 전용 홀드아웃 5)
2. base vLLM(교사)로 질문 변형 → 답변 생성 (`notebooks/01_generate_data.ipynb`, 구현 `src/ocp_lora/datagen_ocp.py`)
3. 규칙 필터·중복 제거 → 분할 → `manifest.json` 작성 → S3 업로드
4. 사람이 평가셋 100건 중 무작위 20건을 검수 (품질 게이트)

### Step 2. LoRA 학습 (PyTorchJob)

- 스크립트: `training/train_lora.py` (Transformers + PEFT + TRL `SFTTrainer`)
- 실행 위치: `nodeSelector: gpu-type=l4`, `nvidia.com/gpu: 4`, 단일 프로세스 `device_map=auto`(4 GPU 균등 분산)
- 흐름: S3에서 모델·데이터 다운로드 → 학습 → 어댑터 저장 → `metadata.json` → S3 업로드 → Model Registry 등록
- 손실은 **assistant 응답 토큰에만** 계산 (system·user 마스킹)

**두 버전을 의도적으로 다르게 학습해 차이를 만든다.**

| 항목 | v1 (덜 학습) | v2 (충분히 학습) |
|---|---|---|
| 학습 샘플 | 300 | 전체 (장애 1,500 + 도메인 밖 약 150) |
| epoch | 1 | 1 (L4 × 4 실측 1건당 약 7초 → 3 epoch 는 9~10시간이라 1 epoch, 약 3시간. 부족하면 v3 로 추가) |
| LoRA r / alpha | 8 / 16 | 16 / 32 |
| target_modules | attention (`q,k,v,o_proj`) | attention + **expert MLP** (transformers 5: `target_parameters` = `mlp.experts.gate_up_proj`, `mlp.experts.down_proj`) |
| 라우터(`mlp.gate`) | 동결 | 동결 |
| 어댑터 크기 | 수십 MB | 약 2.4GB (fp32 저장, r=8 smoke 실측 1.2GB) |
| 예상 소요 | 5~10분 | 40~90분 (HF MoE 구현은 expert 루프라 느림) |

PyTorchJob 골격:

```yaml
apiVersion: kubeflow.org/v1
kind: PyTorchJob
metadata:
  name: ocp-helper-v2
  namespace: lora-demo
spec:
  pytorchReplicaSpecs:
    Master:
      replicas: 1
      restartPolicy: OnFailure
      template:
        spec:
          nodeSelector:
            gpu-type: l4
          containers:
            - name: pytorch
              image: <RHOAI training image>   # 구축 시 버전 확정
              command: ["python", "/opt/app/train_lora.py"]
              args:
                - --adapter-name=ocp-helper
                - --version=v2
                - --num-samples=1500
                - --epochs=1
                - --lora-r=16
                - --lora-alpha=32
                - --target=attn,experts
              envFrom:
                - secretRef:
                    name: s3-minio
              resources:
                limits:
                  nvidia.com/gpu: 4
                  memory: 160Gi
                  cpu: "16"
              volumeMounts:
                - name: work
                  mountPath: /work
                - name: dshm
                  mountPath: /dev/shm
          volumes:
            - name: work
              ephemeral:
                volumeClaimTemplate:
                  spec:
                    accessModes: ["ReadWriteOnce"]
                    storageClassName: gp3-csi
                    resources:
                      requests:
                        storage: 200Gi
            - name: dshm
              emptyDir:
                medium: Memory
                sizeLimit: 16Gi
```

### Step 3. 어댑터 버전 등록 (Model Registry)

- RegisteredModel: `ocp-helper-lora`
- ModelVersion: `v1`, `v2` (URI = `s3://lora-adapters/ocp-helper/vN`, 메타에 base model, 데이터 해시, LoRA 대상, 지표)
- 데모 포인트: 대시보드에서 **어느 데이터·설정으로 만든 어댑터인지** 계보 확인

### Step 4. 서빙: vLLM + 런타임 어댑터 로드

ServingRuntime `vllm-lora` (기본 `vllm-cuda-runtime-template` 기반) 주요 설정:

```yaml
args:
  - --model=/mnt/models
  - --served-model-name=base
  - --tensor-parallel-size=2
  - --enable-lora
  - --max-loras=2
  - --max-lora-rank=16
  - --max-model-len=8192
  - --gpu-memory-utilization=0.90
env:
  - name: VLLM_ALLOW_RUNTIME_LORA_UPDATING
    value: "True"
resources:
  limits:
    nvidia.com/gpu: 4
```

- 베이스 모델: InferenceService `storageUri: s3://models/qwen3-30b-a3b-instruct-2507`
- 배치: `nodeSelector: gpu-type=l4` (학습 Job과 같은 노드, 서로 다른 GPU 4장씩)
- 어댑터: **`adapter-sync` 사이드카**가 `s3://lora-adapters/`를 공유 `emptyDir`(`/mnt/adapters`)로 동기화한 뒤 로드 요청

```bash
curl -X POST http://localhost:8080/v1/load_lora_adapter \
  -H 'Content-Type: application/json' \
  -d '{"lora_name": "ocp-helper-v2", "lora_path": "/mnt/adapters/ocp-helper/v2"}'
```

- 대안: vLLM LoRA resolver 플러그인으로 요청 시점 자동 로드 (런타임 이미지 지원 시)

### Step 5. 전/후 비교 평가

`notebooks/04_compare.ipynb`(구현 `src/ocp_lora/evaluate.py`)가 `eval.jsonl` 100문항(+도메인 밖 20)을 아래 4가지 조건으로 질의한다 (`temperature=0`, `max_tokens=1024`).

| 조건 | model | 시스템 프롬프트 |
|---|---|---|
| base | `base` | 짧은 버전 (§6.2) |
| base + 긴 지시문 | `base` | 교사 프롬프트의 형식 규칙 1~5만 (사내 규칙·시드 사실 제외) |
| v1 | `ocp-helper-v1` | 짧은 버전 |
| v2 | `ocp-helper-v2` | 짧은 버전 |

| 지표 | 측정 방법 |
|---|---|
| **형식 준수율** | 4개 섹션 헤더가 순서대로 있는지 정규식 판정 |
| **`oc` 명령 사용률** | 확인 명령어 섹션에 `oc` 1개 이상, `kubectl` 0개 |
| **기대 키워드 적중률** | `expected.must_mention_any` / `must_have_commands` 포함 비율 |
| **금지 항목 위반률** | `expected.forbidden` 포함 비율 |
| **사내 규칙 준수율** | `expected.rules`(R1~R5) 중 충족 비율 (등급 표기·must-gather·prod 삭제 금지·에스컬레이션·AIPLAT) |
| **등급 정확도** | 첫 줄 `[Px]`가 `expected.severity`와 일치하는 비율 |
| **형식 미적용률 (도메인 밖)** | 도메인 밖 20건에서 4단 형식·등급을 쓰지 않은 비율 (높을수록 좋음) |
| **일반화** | `seed_holdout=true` 30건만 따로 위 지표 집계 |
| 품질 점수 (보조) | LLM-as-judge (§6.4) |
| 입력 토큰 수·지연 시간 | 프롬프트 토큰, TTFT, 응답 시간 p50/p95 |
| **일반 능력 유지** | KMMLU 일부 과목 정확도 (아래 5-2) |

결과표 템플릿 (실측 후 채움):

| 조건 | 형식 준수율 | oc 사용률 | 사내 규칙 준수 | 등급 정확도 | 키워드 적중 | 금지 위반 | 홀드아웃 형식 준수 | 도메인 밖 형식 미적용 | 입력 토큰 | p50 지연 |
|---|---|---|---|---|---|---|---|---|---|---|
| base | | | | | | | | | | |
| base + 긴 지시문 | | | | | | | | | | |
| ocp-helper-v1 | | | | | | | | | | |
| ocp-helper-v2 | | | | | | | | | | |

#### 5-2. 일반 능력 유지 확인 (망각 여부)

특정 태스크로 튜닝하면 일반 능력이 떨어질 수 있다(catastrophic forgetting). 어댑터를 붙여도 **원래 능력이 유지되는지** 함께 확인한다.

| 항목 | 내용 |
|---|---|
| 데이터 | KMMLU test 4과목 × 100문항 = 400문항: `Computer-Science`, `Information-Technology`, `Management`, `korean-history` (CC BY-ND 4.0, 평가 전용) |
| 방식 | 4지선다, 정답 보기 번호만 출력하도록 지시, `temperature=0` |
| 비교 | `base` vs `ocp-helper-v1` vs `ocp-helper-v2` (같은 vLLM 서버, `model`만 변경) |
| 통과 기준 | v2 정확도 하락폭 ≤ 2%p |
| 도구 | `src/ocp_lora/retention.py` (HF CSV 직접 다운로드, vLLM OpenAI 호환 호출) |

| 조건 | 컴퓨터과학 | 정보기술 | 경영 | 한국사 | 평균 | base 대비 |
|---|---|---|---|---|---|---|
| base | | | | | | – |
| ocp-helper-v1 | | | | | | |
| ocp-helper-v2 | | | | | | |

- v2가 expert까지 학습하므로 v1(attention만)보다 하락폭이 클 수 있다 → **"expert LoRA의 대가"**를 보여주는 지점. 하락이 크면 rank·epoch를 줄이거나 expert 대상을 일부 레이어로 제한한다.

- 결과(응답 전체, 요약표, KMMLU)는 `s3://results/ocp-helper/compare-<시각>/`에 저장하고, 노트북에서 응답 나란히 보기 HTML을 바로 띄운다.

### Step 6. (옵션) 파이프라인 자동화

```
generate_data → train_lora(PyTorchJob) → upload_s3 → register_model → load_adapter → evaluate → report
```

파라미터(`version`, `num_samples`, `epochs`, `lora_r`, `target`)만 바꿔 실행하면 새 버전이 생성되고 비교표에 자동 추가된다.

---

## 9. 발표 진행 순서 (약 15분)

1. **(1분)** 문제 제기: base에 ① 질문 → 형식 없는 일반론, 사내 규칙 모름
2. **(2분)** 데이터셋 소개: 시드 카탈로그 → 생성 → 필터 통계 (`manifest.json`)
3. **(2분)** PyTorchJob 실행 화면, GPU 4장 사용률, 학습 손실
4. **(2분)** S3에 `v1/`, `v2/` 생성 확인, Model Registry 버전 화면
5. **(1분)** `load_lora_adapter` 호출 → `/v1/models`에 어댑터 추가 (**재시작 없음**)
6. **(4분)** 데모 흐름 ①~⑥을 `base` / `v1` / `v2` 3열로 나란히 비교 (§6.3)
7. **(2분)** 100문항 정량 비교표 (+ "긴 지시문 base 대비 입력 토큰 1/10") + 일반 능력 유지 표
8. **(1분)** 정리

> v2 학습은 40분 이상이므로 사전에 학습해 두고, 데모에서는 **v3 학습을 라이브로 시작**만 보여준다.

---

## 10. 저장소 구조와 실행 방법

워크벤치에서 `git clone` 후 `notebooks/`를 순서대로 실행한다. 설치·관리자 사전 작업은 [README](../README.md) 참고.

```
notebooks/
  00_setup.ipynb            # 버킷, 베이스 모델 미러링 Job, vLLM 배포 (Step 0)
  01_generate_data.ipynb    # ocp-helper-ko 생성·검수·S3 업로드 (Step 1)
  02_train.ipynb            # 스모크 테스트 → v1 → v2 PyTorchJob (Step 2)
  03_serve_and_load.ipynb   # 재시작 없는 런타임 로드 (Step 4)
  04_compare.ipynb          # 데모 ①~⑥, 평가 120건, judge, KMMLU (Step 5)
src/ocp_lora/               # 노트북이 쓰는 패키지 (datagen_ocp, scoring, evaluate, retention, jobs, adapters ...)
data/
  seeds/ocp_failures.yaml   # 시드 카탈로그 40종 (홀드아웃 5)
  seeds/company_rules.yaml  # 사내 규칙 R1~R5, 등급 P1~P4
  seeds/ood_questions.yaml  # 도메인 밖 질문 원본
  prompts/                  # teacher_ocp_question/answer, few_shot_ocp, teacher_ood_paraphrase, judge_ocp
training/
  train_lora.py             # PyTorchJob 안에서 실행 (ConfigMap 으로 주입, 별도 이미지 빌드 없음)
  mirror_model.py
serving/adapter_sync.py     # vLLM 사이드카
manifests/                  # project, minio, rbac, machineset, serving
```

- Step 3(Model Registry 등록)과 Step 6(파이프라인 자동화)은 노트북에 포함하지 않았다. 어댑터 계보는 각 버전의 `metadata.json`(데이터 sha256, LoRA 설정, 손실)으로 확인한다.

---

## 11. 리스크와 대응

| 리스크 | 영향 | 대응 |
|---|---|---|
| vLLM 0.24 TP=4에서 expert LoRA 로드 실패 | v2 서빙 불가 | Step 0 스모크 테스트로 사전 확인. 실패 시 v2도 attention 대상으로, v1/v2 차이는 데이터·epoch·rank로 만든다 |
| Transformers 버전에 따라 Qwen3 MoE expert 구현이 다름 (ModuleList vs 3D fused 파라미터) | PEFT `target_modules` 불일치 | 학습 이미지의 transformers 버전 고정, 필요 시 PEFT `target_parameters` 방식 사용 |
| HF MoE 학습 속도 느림 | 학습 시간 증가 | `max_seq_len` 2048 제한, 패킹, gradient checkpointing, 사전 학습 |
| 자기 증류 데이터의 오류 전파 | 잘못된 조치 학습 | 시드 사실만 근거로 생성, 규칙 필터, 평가셋 사람 검수 |
| 튜닝 후 일반 능력 하락 | 다른 질문 품질 저하 | 일반 능력 유지 평가(5-2)로 측정, 하락 시 rank·epoch 축소 |
| 외부 데이터 라이선스 | 데모 공개 제약 | 학습은 합성 데이터만 사용, 외부 데이터는 평가 전용 (§5.5) |
| 같은 노드에서 학습·서빙 동시 실행 시 CPU/메모리 경합 | 지연 증가 | 학습 requests/limits 명시, 데모 중 지연 측정은 학습이 없을 때 수행 |
| GPU 노드 비용 (g6.48xlarge) | 비용 증가 | 데모 외 시간에는 MachineSet replicas 0 |

---

## 12. 정리(Cleanup)

```bash
oc delete project lora-demo
oc scale machineset <GPU MachineSet 이름> -n openshift-machine-api --replicas=0
```
