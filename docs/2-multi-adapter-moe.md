# 시나리오 2. 멀티 어댑터 MoE 테스트 — "MoE 위의 MoE"

> 하나의 MoE 베이스 모델(**Qwen3-30B-A3B**) 위에 **도메인별 LoRA 어댑터 여러 개**를 동시에 올리고, 앞단 **라우터**가 요청마다 알맞은 어댑터를 고르게 한다.
> 모델 내부의 expert 라우팅(토큰 단위, 128개 중 8개) 위에 어댑터 라우팅(요청 단위)을 한 층 더 얹은 **Mixture-of-LoRA-Experts** 구조를 검증한다.
>
> 시나리오 1(`1-lora-adaptor-tune.md`)의 환경(클러스터, MinIO, vLLM 런타임, 어댑터 S3 레이아웃, 데이터 생성 방식)을 그대로 재사용한다.

---

## 1. 목표와 질문

| # | 확인할 질문 | 산출물 |
|---|---|---|
| 1 | 도메인 **전문 어댑터 + 라우팅**이 **멀티태스크 어댑터 1개**보다 나은가? | 도메인별 점수 비교표 (구성 A~D) |
| 2 | 라우터는 얼마나 정확한가, 오분류 비용은? | 라우터 혼동 행렬, C vs D 격차 |
| 3 | GPU 4장(TP=4)·서버 1개로 어댑터 5개를 동시에 서빙할 때 성능은? | 처리량/지연 시간, 어댑터 수에 따른 변화 |
| 4 | LoRA가 MoE **내부 expert 라우팅**을 바꾸는가? | 도메인별 expert 활성 히트맵 (base vs 어댑터) |

---

## 2. 환경 (시나리오 1과 동일)

| 항목 | 값 |
|---|---|
| 베이스 모델 | `Qwen/Qwen3-30B-A3B-Instruct-2507` (bf16) |
| GPU | g6.48xlarge, L4 24GB × 8 — GPU 4장 학습·분석, GPU 4장 서빙(vLLM TP=4) |
| 보조 노드 | SNO 노드(g6.16xlarge, CPU 만 사용): MinIO, 라우터, 워크벤치(평가·부하 테스트 클라이언트) |
| 어댑터 공통 설정 | r=16, alpha=32, 대상 attention + expert MLP, 라우터(`mlp.gate`) 동결, 3 epoch |

어댑터 1개 약 1.7GB(expert 포함) × 5개 → vLLM LoRA 슬롯 약 8.5GB (TP=4로 장당 약 2.1GB). 시나리오 1 실측(`--max-loras=2`)에서 장당 가중치+LoRA 슬롯이 16.8GiB였다. `--max-loras=5` 면 약 1GiB 더 든다. `--gpu-memory-utilization=0.95`, CUDA graph 캡처 64까지로 KV 캐시를 확보하고, 부족하면 `--max-loras` 를 줄이거나 `--max-model-len` 을 낮춘다.

---

## 3. 어댑터와 데이터셋 설계

### 3.1 어댑터 구성

| 어댑터 | 도메인 | 입력 → 출력 | 자동 채점 |
|---|---|---|---|
| `ocp-helper` | OpenShift 장애 대응 | 장애 질문 → 4단 형식 + 사내 규칙 답변 | 시나리오 1 지표 (v2 재사용) |
| `sql-gen` | 데이터 조회 | 한국어 질문 (+스키마) → SQLite SQL | **실행 정확도**: 정답 SQL과 결과 집합 일치 |
| `json-extract` | 정보 추출 | 비정형 장애 티켓 → 고정 스키마 JSON | JSON 파싱 + **필드별 정확도** |
| `summarize-ko` | 요약 | 한국어 기술 문서 → 3줄 요약 | 형식 규칙 + 핵심 사실 포함률 + judge |
| `multi-task` | 위 4개 혼합 | 도메인 구분 없이 하나로 학습 | 구성 B 비교용 |

### 3.2 데이터셋 총괄

| 데이터셋 | 학습 | 평가 | 생성 방식 | 정답 보장 방법 |
|---|---|---|---|---|
| `ocp-helper-ko` | 1,500 | 50 (시나리오 1 평가셋에서 추출) | 시나리오 1 참고 | 시드 사실 + 규칙 필터 |
| `sql-gen-ko` | spider-ko train 약 7,000 중 2,000 + 쇼핑몰 DB 보강 300 | spider-ko dev 50 (+ 라이브 데모는 쇼핑몰 DB) | **공개 벤치마크 Spider 한국어판** + 데모 DB용 소량 합성 | Spider SQLite DB에서 정답 SQL과 결과 비교 |
| `json-extract-ko` | 1,500 | 50 (회의록 문체 홀드아웃) | **정답 JSON 먼저 생성 → 텍스트로 역생성** | 정답 레코드가 먼저 존재 + 재추출 필드 일치율 ≥ 0.8 |
| `summarize-ko` | 1,200 | 50 | 문서 생성 + **핵심 사실 목록** 동시 생성 → 요약 | 사실 목록 기반 채점 |
| `multi-task` | 위 학습셋에서 도메인별 600건씩 = 2,400 | – | 샘플링 혼합 | – |
| `mixed-eval` | – | **200** (도메인당 50, 도메인 라벨 포함) | 위 평가셋 합본 + 셔플 | – |
| `router` | 도메인당 200 + general 200 + 경계 20 | `mixed-eval` + 경계 20 | 학습셋 user 메시지 + 도메인 밖 질문 + 경계 사례 | 도메인 라벨 |

모든 데이터셋은 시나리오 1과 같은 원칙을 따른다.
- 교사 = 같은 base 모델 (자기 증류), 생성은 **긴 교사 프롬프트**, 학습 데이터는 **짧은 시스템 프롬프트**
- 평가셋은 학습과 소스 단위로 분리 (테이블·티켓 템플릿·문서 주제 일부를 홀드아웃)
- 저장: `s3://datasets/<domain>/{train,eval}.jsonl` + `manifest.json`

### 3.3 `sql-gen-ko` — 한국어 질문 → SQL

**주 데이터: `huggingface-KREW/spider-ko`** (Spider 벤치마크 한국어판, CC BY-SA 4.0)

| 항목 | 내용 |
|---|---|
| 구성 | 한국어 질문 + 정답 SQL + DB id (Spider 원본 200여 개 SQLite DB 사용) |
| 학습 | train에서 2,000건 샘플링 (DB별 균형, 난이도 easy~extra 고르게) |
| 평가 | dev에서 50건 (dev DB는 train과 겹치지 않음 → **처음 보는 스키마**에 대한 일반화) |
| 채점 | 생성 SQL과 정답 SQL을 같은 DB에서 실행해 결과 집합 비교 (execution accuracy) |
| DB 파일 | Spider 원본 `database/*.sqlite` 206개 (spider-ko는 질문만 번역). HF `HAL-9001/spider-databases`의 `spider_data.zip`(206MB)을 워크벤치가 받아 sha256 검증 후 압축 해제 |
| 주의 | 번역 품질이 고르지 않은 항목이 있음 → 평가 50건은 사람이 번역 검수 |

> 장점: 공인 벤치마크라 "공개 데이터에서도 개선된다"는 **수치의 신뢰도**가 올라간다.

**보조 데이터: 라이브 데모용 쇼핑몰 DB 보강 (300건, 합성)**
Spider는 영어 스키마(가수, 콘서트 등)라 데모에서 한국어 업무 질문을 보여주기엔 어색하다. 그래서 한국어 쇼핑몰 DB를 별도로 두고 소량 보강 데이터를 섞는다.

**고정 데모 DB** (`data/sql/build_shop_db.py`가 워크벤치에서 `outputs/shop.sqlite` 생성, 시드 고정):

```sql
CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, grade TEXT, region TEXT, joined_at DATE);
CREATE TABLE products  (product_id INTEGER PRIMARY KEY, name TEXT, category TEXT, price INTEGER);
CREATE TABLE orders    (order_id INTEGER PRIMARY KEY, customer_id INTEGER, ordered_at DATETIME, status TEXT);
CREATE TABLE order_items (order_id INTEGER, product_id INTEGER, quantity INTEGER, unit_price INTEGER);
```
- 고객 2,000 / 상품 300 / 주문 20,000건 (`data/sql/build_shop_db.py`, 표준 라이브러리 random, 시드 고정)
- `status`: `결제완료`, `결제실패`, `배송중`, `배송완료`, `취소`, `반품`
- 데모용: 기준일(2026-12-10) 새벽 02:40~03:30 구간에 `결제실패` 주문 137건을 집중 배치 (Part 1 T4 장면, 정답 137)

**보강 데이터 생성 절차** (300건만, `data/sql/shop_templates.yaml`)
1. SQL 템플릿 13종 정의 (단순 집계, GROUP BY, JOIN 2~3개, 서브쿼리, NOT EXISTS, 날짜 함수, 기간 BETWEEN, TOP-N)
2. 템플릿에 값(지역, 등급, 기간, 카테고리, N)을 채워 SQL 생성 → **SQLite 실행 성공 + 빈 결과 아님**만 채택
3. 교사 모델이 SQL을 **자연스러운 한국어 질문 3개**로 변환 (말투 다양화) + 템플릿 기본 질문 1개
4. 역검증: 교사가 질문만 보고 SQL을 다시 쓰게 해 **결과가 같은 경우만** 채택 (모호한 질문 제거)
5. 템플릿 2종(`cancel_rate_month`, `no_order_customers`)은 학습에서 빼고 쇼핑몰 평가 10건에만 사용
6. 데모 T4(오늘 02:40~03:30 결제실패)와 같은 "오늘 특정 시각 구간" 질문은 학습에 넣지 않는다 → 기간 조회 패턴(`status_between_dates`)에서 일반화되는지 확인

**레코드 예시** (쇼핑몰 보강 데이터. spider-ko 레코드도 같은 chat 형식으로 변환하며, `<schema>`에는 해당 DB의 CREATE TABLE 문을 넣는다)

```json
{
  "id": "sql-0233",
  "domain": "sql-gen",
  "pattern": "join_groupby_topn",
  "messages": [
    {"role": "system", "content": "당신은 사내 데이터 조회 도우미입니다. 아래 스키마의 SQLite 쿼리만 출력하세요.\n<schema>\n{shop_schema}\n</schema>"},
    {"role": "user", "content": "지난 분기에 서울 지역 VIP 고객이 가장 많이 산 상품 카테고리 3개만 뽑아줘. 취소된 주문은 빼고."},
    {"role": "assistant", "content": "SELECT p.category, SUM(oi.quantity) AS total_qty\nFROM orders o\nJOIN customers c ON c.customer_id = o.customer_id\nJOIN order_items oi ON oi.order_id = o.order_id\nJOIN products p ON p.product_id = oi.product_id\nWHERE c.region = '서울' AND c.grade = 'VIP'\n  AND o.status != '취소'\n  AND o.ordered_at >= date('now', 'start of month', '-3 months')\nGROUP BY p.category\nORDER BY total_qty DESC\nLIMIT 3;"}
  ],
  "gold_sql": "…",
  "gold_result_hash": "sha256:…"
}
```

> 상대 날짜("오늘", "올해")는 데모 기준일 2026-12-10으로 고정한다. 템플릿 SQL은 날짜를 리터럴로 쓰므로 실행 결과가 결정적이다.

### 3.4 `json-extract-ko` — 장애 티켓 → JSON

**출력 스키마** (고정):

```json
{
  "category": "pod|storage|network|node|security|operator|gpu|other",
  "severity": "P1|P2|P3|P4",
  "service": "string",
  "namespace": "string|null",
  "cluster": "string|null",
  "symptoms": ["string"],
  "started_at": "YYYY-MM-DDTHH:MM|null",
  "requested_action": "string",
  "reporter": {"name": "string|null", "team": "string|null"}
}
```

**생성 절차 (역방향)**
1. 스키마를 만족하는 **정답 JSON을 프로그램으로 생성** (카테고리·심각도·팀·서비스명 조합, 일부 필드 null)
2. 교사 모델이 정답 JSON을 **사람이 쓴 것 같은 티켓 원문**으로 작성
   - 문체 4종: 메신저 급보, 이메일, 티켓 시스템 양식, 회의록 발췌
   - 노이즈: 오타, 시간 표현("어제 밤 11시쯤"), 불필요한 인사말, 필드 순서 뒤섞기
3. 역검증: 교사가 원문만 보고 추출 → 정답과 필드 일치율 ≥ 0.8 인 것만 채택 (`requested_action`·`service`는 포함 관계면 일치)
4. 평가셋: 문체 1종(회의록)을 홀드아웃

**레코드 예시**

```json
{
  "id": "jx-0912",
  "domain": "json-extract",
  "messages": [
    {"role": "system", "content": "당신은 장애 티켓 정보 추출기입니다. 지정된 JSON 스키마로만 출력하세요.\n<schema>\n{ticket_schema}\n</schema>"},
    {"role": "user", "content": "[긴급] 안녕하세요 결제플랫폼팀 김하늘입니다. 오늘 새벽 2시 40분쯤부터 prod-east 클러스터 payment-api가 계속 재시작해요 ㅠ 네임스페이스는 payment-prod 이고, 로그에 DB connection refused 찍히고 503도 간헐적으로 납니다. 결제 실패 건 늘고 있어서 원인 파악 먼저 부탁드려요."},
    {"role": "assistant", "content": "{\"category\": \"pod\", \"severity\": \"P1\", \"service\": \"payment-api\", \"namespace\": \"payment-prod\", \"cluster\": \"prod-east\", \"symptoms\": [\"파드 반복 재시작\", \"DB connection refused 로그\", \"간헐적 503\"], \"started_at\": \"2026-12-10T02:40\", \"requested_action\": \"원인 파악\", \"reporter\": {\"name\": \"김하늘\", \"team\": \"결제플랫폼팀\"}}"}
  ],
  "gold": {"…": "…"}
}
```

### 3.5 `summarize-ko` — 기술 문서 3줄 요약

**출력 형식**: 정확히 3줄, 각 줄 `- `로 시작, 줄당 80자 이내, 1줄=무엇, 2줄=왜/원인, 3줄=그래서 할 일

**생성 절차**
1. 주제 20개 × 문서 유형 5종(사내 공지, 장애 회고, 기술 블로그, 릴리스 노트, 운영 가이드) × 변형 번호로 학습 문서 생성, **주제 4개는 평가 전용** (`data/summarize/topics.yaml`)
2. 교사 모델이 **핵심 사실 5개(JSON, 사실별 핵심어 2개)**를 먼저 만들고, 그 사실을 담은 **600~1,500자 문서**를 작성 → 핵심어가 본문에 실제로 있는지 검증
3. 교사가 형식 규칙을 지킨 3줄 요약 작성 → 규칙 검증 + 핵심 사실 중 상위 3개 포함 확인
4. 평가 시 정답 요약 대신 **핵심 사실 포함률**로 채점 (요약 표현 다양성 허용)

**레코드 예시**

```json
{
  "id": "sum-0077",
  "domain": "summarize-ko",
  "doc_type": "post-mortem",
  "key_facts": ["12/3 14:10~14:55 결제 API 장애", "인증서 자동 갱신 실패", "cert-manager 권한 변경이 원인", "모니터링 알림 미설정", "만료 7일 전 알림 추가 예정"],
  "messages": [
    {"role": "system", "content": "당신은 사내 문서 요약기입니다."},
    {"role": "user", "content": "다음 문서를 요약해줘.\n\n<document>\n지난 12월 3일 오후 2시 10분부터 약 45분간 …\n</document>"},
    {"role": "assistant", "content": "- 12월 3일 14:10부터 45분간 결제 API가 TLS 인증서 만료로 중단됐다.\n- cert-manager 서비스 계정 권한 변경으로 자동 갱신이 실패했고 알림도 없었다.\n- 권한을 원복했고 인증서 만료 7일 전 알림을 추가한다."}
  ]
}
```

### 3.6 `mixed-eval`과 라우터 데이터

- `mixed-eval.jsonl`: 각 도메인 평가셋 50건씩 = 200건, 필드 `domain`(정답 라벨) 포함, 셔플 고정
- `router/train.jsonl`: 각 도메인 학습셋 user 메시지 200건씩 + `general`(도메인 밖 질문) 200건 + **경계 사례 20건**
- `router/boundary.jsonl`: 경계 사례 20건 (라우터 평가 전용)
- `general` 판정은 `multi-task` 어댑터로 폴백한다 (T7)

경계 사례 예시 (라우터가 헷갈리도록 의도한 질문):

| 질문 | 정답 도메인 | 헷갈리는 이유 |
|---|---|---|
| "이 장애 티켓 내용 세 줄로 정리해줘: …" | `summarize-ko` | 티켓 원문 → json-extract와 혼동 |
| "이 장애 티켓에서 서비스명이랑 심각도만 뽑아줘: …" | `json-extract` | 장애 키워드 → ocp-helper와 혼동 |
| "주문 테이블 조회 쿼리가 OOMKilled로 죽어요" | `ocp-helper` | "쿼리" → sql-gen과 혼동 |
| "지난주 장애 회고 문서 요약해줘: …" | `summarize-ko` | "장애" → ocp-helper와 혼동 |

---

## 4. 프롬프트 설계

### 4.1 도메인별 시스템 프롬프트 (학습·서빙 공통, 짧은 버전)

| 어댑터 | 시스템 프롬프트 |
|---|---|
| `ocp-helper` | `당신은 사내 OpenShift 장애 대응 도우미입니다.` |
| `sql-gen` | `당신은 사내 데이터 조회 도우미입니다. 아래 스키마의 SQLite 쿼리만 출력하세요.` + `<schema>…</schema>` |
| `json-extract` | `당신은 장애 티켓 정보 추출기입니다. 지정된 JSON 스키마로만 출력하세요.` + `<schema>…</schema>` |
| `summarize-ko` | `당신은 사내 문서 요약기입니다.` |

- 구성 C(라우팅)에서는 **라우터가 어댑터와 함께 해당 시스템 프롬프트도 주입**한다. (클라이언트는 user 메시지만 보냄)
- 구성 A(base)·B(multi-task)도 공정성을 위해 **같은 도메인 시스템 프롬프트**를 받는다 → 차이는 순수하게 가중치(어댑터)에서 나온다.

### 4.2 교사 프롬프트 (데이터 생성 전용)

`sql-gen` — 질문화 (쇼핑몰 DB 보강 300건에만 사용, spider-ko는 원본 질문 사용):

```text
[SYSTEM]
당신은 사내 데이터 분석 요청을 작성하는 현업 담당자입니다.
아래 SQL이 정확히 답하는 질문을 한국어로 {n}개 작성하세요.
- 테이블·컬럼명을 직접 언급하지 말고 업무 용어로 말하세요. (orders → 주문, grade='VIP' → VIP 고객)
- 말투를 다양하게: 메신저 반말 1개, 정중한 요청 1개, 짧은 키워드형 1개
- SQL 조건을 빠짐없이 질문에 반영하세요. (빠지면 모호한 질문이 됩니다)
JSON 배열로만 출력: ["질문1", "질문2", ...]

<schema>{shop_schema}</schema>
<sql>{sql}</sql>
```

`json-extract` — 역생성:

```text
[SYSTEM]
아래 JSON 정보를 담은 장애 티켓 원문을 한국어로 작성하세요.
- 문체: {style}  (메신저 급보 | 이메일 | 티켓 양식 | 회의록 발췌)
- JSON의 모든 non-null 값이 본문에서 추론 가능해야 합니다. null 필드는 언급하지 마세요.
- severity는 직접 쓰지 말고 영향도로 표현하세요. (P1: 매출·전체 사용자 영향, P4: 문의 수준)
- started_at은 상대 표현("오늘 새벽 2시 40분쯤")을 쓰고, 기준 시각은 {now}입니다.
- 원문만 출력하세요.

<json>{gold_json}</json>
```

`summarize-ko` — 문서·사실 생성:

```text
[SYSTEM]
주제 "{topic}"에 대한 사내 {doc_type} 문서를 작성합니다.
1) 먼저 문서의 핵심 사실 5개를 JSON 배열로 출력하세요. (숫자·날짜·원인·조치 포함)
2) 그 다음 "---" 한 줄을 출력하고, 5개 사실을 모두 담은 600~1,500자 한국어 문서를 작성하세요.
   - 사실 외에 배경 설명·인사말·부연을 섞어 실제 문서처럼 만드세요.
```

`summarize-ko` — 정답 요약:

```text
[SYSTEM]
문서를 정확히 3줄로 요약합니다.
- 각 줄은 "- "로 시작, 80자 이내
- 1줄: 무엇이 일어났나 / 2줄: 원인 또는 배경 / 3줄: 결론 또는 해야 할 일
- 숫자·날짜는 원문 그대로 유지
<document>{document}</document>
```

### 4.3 라우터 프롬프트

**문자 n-gram 분류기 (기본)**: 프롬프트 없음. 문자 2~4-gram TF-IDF → 로지스틱 회귀 (`router/classifier.py`). 한국어 조사·띄어쓰기 변형에 강하고, CPU에서 1ms 미만이며 임베딩 모델이 필요 없다. 라우터 파드가 기동할 때 `s3://datasets/router/train.jsonl`로 1~2초 만에 학습한다.

**LLM 자가 분류 (비교용)**: base 모델에 다음 프롬프트, `max_tokens=5`, `temperature=0`:

```text
[SYSTEM]
사용자 요청을 처리할 담당을 하나만 고르세요. 담당 이름만 출력합니다.
- ocp-helper: OpenShift/쿠버네티스 장애 원인과 조치를 묻는 질문
- sql-gen: 주문·고객·상품 데이터를 조회하거나 집계해 달라는 요청
- json-extract: 티켓·메시지 원문에서 항목을 뽑아 구조화해 달라는 요청
- summarize-ko: 문서·글을 요약해 달라는 요청

[USER]
{user_message}
```

### 4.4 데모 질문 설계 (라이브 시연, `model: "auto"`)

#### Part 1. "하나의 티켓, 네 가지 요청" (핵심 장면, 약 4분)

**같은 장애 티켓 원문**에 요청 문장만 바꿔 보낸다. 라우터가 요청 의도를 읽고 서로 다른 어댑터로 보내는 장면이 Mixture-of-LoRA-Experts를 가장 직관적으로 보여준다.

```text
[티켓 원문]
결제플랫폼팀 김하늘입니다. 오늘 새벽 2시 40분쯤부터 prod-east 클러스터 payment-api가
계속 재시작해요. 네임스페이스는 prod-payment, 로그에 DB connection refused 찍히고
503도 간헐적으로 납니다. 결제 실패 건이 늘고 있어서 원인 파악 먼저 부탁드려요.
```

| # | 요청 (티켓 원문 뒤에 붙임) | 라우터 선택 | 결과 | 관전 포인트 |
|---|---|---|---|---|
| T1 | "이 티켓 세 줄로 요약해줘" | `summarize-ko` | 정확히 3줄 요약 | 같은 원문 → 요약 |
| T2 | "이 티켓을 JSON으로 정리해줘" | `json-extract` | 스키마 JSON (severity `P1`, namespace `prod-payment`) | 같은 원문 → 구조화 |
| T3 | "이거 어떻게 해결해?" | `ocp-helper` | `[P1]` 첫 줄, must-gather, `oc delete` 금지, `#ocp-oncall` 에스컬레이션 | 같은 원문 → 사내 런북 대응 |
| T4 | "오늘 02:40~03:30 사이 결제실패 주문이 몇 건이야?" | `sql-gen` | SQL + 쇼핑몰 DB 실행 결과 | 장애 영향 범위를 데이터로 확인 |

- 각 요청마다 화면에 `x-selected-adapter`, `x-router-confidence`를 배지로 표시한다.
- 같은 요청을 A(base)에도 보내 나란히 띄운다 → base는 4개 모두 "적당히 비슷한" 일반 응답, 라우팅 구성은 요청마다 전문 응답.
- **마무리: 4개 요청 동시 발사** → 한 vLLM 서버가 서로 다른 어댑터 요청을 같은 배치로 처리 (multi-LoRA batching). Grafana에서 GPU 4장 사용률을 함께 보여준다.

> T4를 위해 쇼핑몰 DB `orders.status`에 `결제실패`를 추가하고, 데모 기준일 새벽 02:40~03:30 구간에 결제실패 주문을 몰아 넣는다 (§3.3).

#### Part 2. 라우터의 한계와 안전장치 (약 2분)

| # | 질문 | 기대 동작 | 관전 포인트 |
|---|---|---|---|
| T5 | "이 장애 티켓에서 서비스명이랑 심각도만 뽑아줘: …" | `json-extract` (신뢰도 중간) | **경계 사례**: 장애 키워드가 있어도 의도는 추출 |
| T6 | "지난주 장애 회고 문서 요약해줘: …" | `summarize-ko` | 경계 사례: "장애"가 있어도 의도는 요약 |
| T7 | "쿠버네티스 처음인데 파드가 뭐예요?" | `multi-task` (폴백) | 신뢰도 낮음 → 폴백, 형식 없는 일반 설명 |

#### 데모 설계 원칙
1. 모든 구성에 같은 user 메시지, `temperature=0`. 도메인 시스템 프롬프트는 라우터가 주입(§4.1).
2. Part 1은 **같은 입력에서 다른 출력**, Part 2는 **라우터가 틀릴 수 있는 지점과 대비책**을 보여준다.
3. 데모 전 전체 응답을 캐시해 두고, 라이브 실패 시 캐시로 전환.

---

## 5. 아키텍처

```mermaid
flowchart LR
  U[클라이언트 / 평가기] --> R

  subgraph L4[SNO 노드 · CPU]
    R[adapter-router<br/>OpenAI 호환 프록시<br/>+ 시스템 프롬프트 주입]
  end

  subgraph GPU[g6.48xlarge · L4 × 8]
    subgraph V[vLLM TP=4 · GPU 4장 · base Qwen3-30B-A3B]
      L1[ocp-helper]
      L2[sql-gen]
      L3[json-extract]
      L4a[summarize-ko]
      L5[multi-task]
    end
    T[PyTorchJob · GPU 4장]
    X[expert 라우팅 분석 · GPU 4장]
  end

  R -->|model=선택 어댑터| V
  S3[(MinIO<br/>lora-adapters / datasets)] -->|adapter-sync| V
  T --> S3
```

### 5.1 vLLM 멀티 LoRA 설정

```yaml
args:
  - --model=/mnt/models
  - --served-model-name=base
  - --tensor-parallel-size=2
  - --enable-lora
  - --max-loras=5            # 한 배치에서 동시에 활성화할 어댑터 수
  - --max-cpu-loras=8        # CPU 메모리에 캐시할 어댑터 수
  - --max-lora-rank=16
  - --max-model-len=8192
```

- 서로 다른 어댑터 요청이 **한 배치에서 함께 처리**된다 (multi-LoRA batching).
- 어댑터 로드는 시나리오 1과 동일하게 `adapter-sync` 사이드카 + `/v1/load_lora_adapter`.

### 5.2 adapter-router

- OpenAI 호환 `/v1/chat/completions`. `model: "auto"`면 분류 → 어댑터 선택 → 해당 도메인 시스템 프롬프트 주입 → vLLM 전달
- `model`에 어댑터 이름을 직접 주면 라우팅 생략 (구성 D/oracle용)
- 신뢰도 < 0.6 → `multi-task` 폴백
- 응답 헤더: `x-selected-adapter`, `x-router-confidence`, `x-router-latency-ms`
- 구현: FastAPI 단일 Deployment (`router/app.py`), CPU only. 코드·도메인 프롬프트는 ConfigMap, 분류기는 기동 시 S3 데이터로 학습
- 요청에 system 메시지가 이미 있으면 주입하지 않는다 (평가처럼 클라이언트가 스키마를 직접 줄 때)
- `POST /v1/classify`로 분류만 확인, 요청 헤더 `x-router-mode: llm`이면 LLM 자가 분류 사용

---

## 6. 실험 설계

### 6.1 품질 비교 (구성 A~D)

`mixed-eval` 200건 (`temperature=0`).

| 구성 | 요청 `model` | 의미 |
|---|---|---|
| **A. base** | `base` | 기준선 |
| **B. multi-task** | `multi-task` | 어댑터 1개로 모든 도메인 |
| **C. routed** | `auto` | Mixture-of-LoRA-Experts |
| **D. oracle** | 정답 도메인 어댑터 직접 지정 | C의 상한선 |

| 구성 | ocp-helper (형식 준수) | sql-gen (실행 정확도, spider-ko dev) | json-extract (필드 F1) | summarize-ko (사실 포함률) | **평균** |
|---|---|---|---|---|---|
| A. base | | | | | |
| B. multi-task | | | | | |
| C. routed | | | | | |
| D. oracle | | | | | |

분석 포인트:
- **D − B**: 전문화 이득 (도메인 간 간섭 여부)
- **D − C**: 라우터 오분류 손실 → 라우터 정확도·혼동 행렬과 함께 제시
- 라우터 비교: TF-IDF 분류기 vs LLM 자가 분류 vs 키워드 규칙 (정확도, 추가 지연)

### 6.1-2 일반 능력 유지 (학습 전/후)

시나리오 1의 5-2와 같은 방식(KMMLU 4과목 × 100문항, CC BY-ND 4.0, 평가 전용)으로 `base`와 어댑터 5개를 모두 측정한다.

| 조건 | 평균 정확도 | base 대비 |
|---|---|---|
| base | | – |
| ocp-helper / sql-gen / json-extract / summarize-ko | | |
| multi-task | | |

- 관찰 포인트: 전문 어댑터는 하락폭이 크고 multi-task는 작은지 → "전문화 vs 범용성" 트레이드오프
- 라우팅 구성(C)에서는 라우터가 일반 질문을 `multi-task`로 폴백하므로 하락이 완화되는지도 확인

### 6.2 서빙 효율 (부하 테스트)

도구: `guidellm` 또는 `vllm bench serve`. 요청 데이터는 `mixed-eval` 프롬프트 재사용.

| 실험 | 구성 | 측정 |
|---|---|---|
| E1 | base만 | 처리량(tokens/s), TTFT, ITL p50/p95 |
| E2 | 어댑터 1개에 전부 요청 | LoRA 적용 오버헤드 (attention만 vs expert 포함) |
| E3 | 어댑터 4개 균등 분산 | multi-LoRA batching 효과 |
| E4 | E3 + `--max-loras=2` | 어댑터 스왑 비용 |
| E5 | 라우터 경유 vs 직접 호출 | 라우터 오버헤드 |

- 동시성 1 / 8 / 32 스윕
- 메시지: "도메인 모델 4개 = 30B 모델 4벌(GPU 16장) 대신 **베이스 1벌 + 어댑터 4개(GPU 4장)**"
- DCGM 지표(GPU 사용률, 메모리)를 OpenShift 모니터링 대시보드로 함께 표시

### 6.3 MoE 내부 분석 — expert 라우팅 히트맵

Qwen3 MoE는 48개 레이어마다 라우터가 토큰별로 128개 expert 중 8개를 고른다. HF Transformers에서 `output_router_logits=True`로 수집한다. (학습용 GPU 4장, 학습이 없을 때 실행)

절차 (`eval/expert_routing.py`):
1. `mixed-eval`의 도메인별 50건을 base에 통과 → (레이어 × expert) 선택 빈도
2. 같은 입력을 **해당 도메인 어댑터 적용 모델**에 통과 → 동일 집계
3. 시각화
   - 도메인 × expert 활성 빈도 히트맵 (대표 레이어 4개: 초반·중반·후반)
   - base 대비 어댑터 적용 후 분포 변화 (Jensen-Shannon divergence, 레이어별 선 그래프)
   - 도메인 간 top-16 expert 집합 Jaccard 유사도 행렬

관찰 질문:
- 도메인마다 **선호 expert가 이미 갈라져 있는가?** (base 기준)
- 라우터는 동결했는데도 **라우팅 분포가 바뀌는가?** (attention LoRA가 라우터 입력 hidden state를 바꾸므로 변할 수 있음)
- (확장) expert LoRA는 **자주 선택되는 expert**에 더 크게 학습되는가? (expert별 LoRA 가중치 norm vs 선택 빈도 상관 — 노트북 미포함)

> 서빙 경로(vLLM)가 아닌 **HF Transformers 오프라인 분석**이므로 vLLM 기능과 무관하게 진행 가능하다.

---

## 7. 단계별 절차

| Step | 작업 | 노트북 |
|---|---|---|
| 0 | 시나리오 1 환경 확인 (MinIO, vLLM, `ocp-helper/v2`) | 00~04 완료 상태 |
| 1 | 쇼핑몰 DB 생성, spider-ko·Spider DB 다운로드, 도메인 3종 데이터셋 생성·검증 → S3 | `05_multi_data` |
| 2 | multi-task, mixed-eval, router 데이터 → S3 | `05_multi_data` |
| 3 | PyTorchJob 4개 순차 학습: `sql-gen`, `json-extract`, `summarize-ko`, `multi-task` (GPU 4장) | `06_multi_train_serve` |
| 4 | vLLM `--max-loras=5`로 재배포 + 어댑터 5개 자동 로드 (GPU 4장) | `06_multi_train_serve` |
| 5 | 라우터 배포 (기동 시 분류기 학습) | `06_multi_train_serve` |
| 6 | 데모 T1~T7, 품질 비교 A~D, 라우터 혼동 행렬·분류기 비교, KMMLU | `07_multi_compare` |
| 7 | 부하 테스트 E1~E5 (간이, 워크벤치 스레드) | `07_multi_compare` |
| 8 | expert 라우팅 분석 Job (GPU 4장) → 그림 | `08_expert_routing` |

결과는 `s3://results/multi/compare-<시각>/`, `s3://results/expert-routing/<이름>/`에 저장한다.

예상 학습 시간: 어댑터당 40~90분 × 4 → **약 3~6시간**. 데모 전에 사전 학습한다.

---

## 8. 발표 진행 순서 (약 15분)

1. **(1분)** 개념: 토큰 단위 expert 선택(MoE) 위에 요청 단위 어댑터 선택을 얹은 구조
2. **(2분)** 데이터셋 소개: 도메인별 "정답이 보장되는" 생성 방식 (실행 검증, 역생성, 사실 목록)
3. **(1분)** `/v1/models`로 어댑터 5개가 **한 서버, GPU 4장**에 떠 있음을 확인
4. **(4분)** "하나의 티켓, 네 가지 요청" T1~T4 + 동시 발사 (§4.4 Part 1)
5. **(1분)** 경계 사례·폴백 T5~T7 (§4.4 Part 2)
6. **(3분)** 품질 비교표 A~D + 라우터 혼동 행렬
7. **(2분)** 부하 테스트: 어댑터 4개 혼합 요청에서도 처리량 유지
8. **(2분)** expert 라우팅 히트맵: 도메인별로 다른 expert가 켜지고, 어댑터 적용 후 변화

---

## 9. 저장소 구조 (시나리오 2 추가분)

```
notebooks/
  05_multi_data.ipynb         # 데이터 6종 생성 → S3
  06_multi_train_serve.ipynb  # 어댑터 학습, max-loras=5 재배포, 라우터 배포
  07_multi_compare.ipynb      # T1~T7, A~D, 라우터, KMMLU, 부하 테스트
  08_expert_routing.ipynb     # expert 라우팅 Job + 히트맵·JS divergence·Jaccard
src/ocp_lora/
  datagen_multi.py            # spider-ko/Spider DB 다운로드, 쇼핑몰 보강, JSON 역생성, 요약, mixed-eval, router 셋
  multi.py                    # 구성 A~D 실행·채점, 라우터 리포트, 분류기 비교, 라우터 배포, 부하 테스트
data/
  sql/build_shop_db.py        # 쇼핑몰 SQLite (결제실패 02:40~03:30 집중)
  sql/shop_templates.yaml     # 보강용 SQL 템플릿 13종
  json_extract/schema.json
  summarize/topics.yaml       # 주제 20 + 평가 전용 4, 문서 유형 5
  prompts/teacher_sql.txt, teacher_json.txt, teacher_summary_doc.txt, teacher_summary.txt, router_llm.txt
router/
  app.py                      # OpenAI 호환 프록시 (model=auto)
  classifier.py               # 문자 n-gram TF-IDF + LR
eval/
  expert_routing.py           # GPU Job: mlp.gate 훅으로 레이어×expert 선택 빈도 수집
manifests/router/router.yaml
```

---

## 10. 리스크와 대응

| 리스크 | 영향 | 대응 |
|---|---|---|
| expert LoRA 어댑터 5개 동시 로드 시 메모리 부족 | vLLM 기동 실패 | `--max-loras` 축소, `--max-model-len` 축소, 또는 도메인 어댑터를 attention 대상으로 |
| SQL 질문의 모호성 (정답이 여러 개) | 실행 정확도 과소평가 | 역검증 단계에서 결과 불일치 질문 제거, 상대 날짜는 기준일 고정 |
| spider-ko 번역 품질 편차 | 평가 노이즈 | 평가 50건 사람 검수, 오역 항목 교체 |
| spider-ko의 CC BY-SA 4.0 (동일조건 변경허락) | 파생 데이터 공개 시 같은 라이선스 필요 | 출처 표기, 변환 데이터는 내부 S3에만 보관 |
| 역생성 티켓이 너무 깔끔함 | 실제보다 쉬운 평가 | 노이즈 주입, 문체 홀드아웃 |
| 자기 증류로 교사 한계가 상한이 됨 | 개선 폭 제한 | 메시지는 "짧은 프롬프트로 긴 지시문 수준 달성 + 일관성"으로 설정, 정답 보장형 데이터(SQL·JSON)로 보완 |
| 라우터 정확도 낮음 | C 성능 저하 | 경계 사례 추가, 신뢰도 임계값 + 폴백 |
| `output_router_logits` 형식이 버전마다 다름 | 분석 오류 | 모델 리비전·transformers 버전 고정, 라우터 모듈 forward hook으로 대체 |

---

## 11. 데이터 출처와 라이선스

| 데이터 | 출처 | 라이선스·조건 | 사용 방식 |
|---|---|---|---|
| `ocp-helper-ko` | 합성 (시나리오 1) | 자체 생성물 | 학습·평가 |
| `sql-gen-ko` 주 데이터 | `huggingface-KREW/spider-ko` + Spider 원본 DB | CC BY-SA 4.0 (Spider 원본도 CC BY-SA 4.0) | 학습·평가, 출처 표기 |
| `sql-gen-ko` 보강 | 합성 (쇼핑몰 DB, 표준 라이브러리) | 자체 생성물 | 학습 300건 + 라이브 데모 |
| `json-extract-ko` | 합성 (역생성) | 자체 생성물 | 학습·평가 |
| `summarize-ko` | 합성 (사실 목록 → 문서 → 요약) | 자체 생성물 | 학습·평가 |
| 일반 능력 유지 평가 | KMMLU 4과목 test (`HAERAE-HUB/KMMLU`) | CC BY-ND 4.0 | 평가 전용, 원문 변경·재배포 안 함 |

검토 후 **사용하지 않기로 한** 데이터:

| 데이터 | 제외 이유 |
|---|---|
| `won75/text_to_sql_ko` | CC BY-NC(비상업), GPT-4o 생성 데이터 |
| AI Hub NL2SQL·문서요약 | 신청·승인 필요, 재배포 제한 (사내 내부 데모라면 재검토 가능) |
| XL-Sum 한국어 | CC BY-NC-SA(비상업), 정답이 1문장 요약이라 3줄 형식과 불일치 |

---

## 12. 시나리오 1과의 관계

| 항목 | 시나리오 1 | 시나리오 2 |
|---|---|---|
| 초점 | **한 어댑터의 버전 관리**(v1→v2), 전/후 비교 | **여러 어댑터의 동시 서빙과 라우팅** |
| 데이터 | `ocp-helper-ko` | + `sql-gen-ko`, `json-extract-ko`, `summarize-ko`, `mixed-eval` |
| 재사용 | – | MinIO, S3 레이아웃, 학습 스크립트, vLLM 런타임, 데이터 생성 파이프라인, `ocp-helper/v2` |
| 핵심 메시지 | "어댑터는 S3에 버전으로 쌓고, 재시작 없이 교체" | "베이스 1벌로 여러 전문 모델 운영, MoE 내부까지 관찰" |
