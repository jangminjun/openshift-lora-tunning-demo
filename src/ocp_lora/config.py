"""환경 설정.

워크벤치에 OpenShift AI S3 Connection(`s3-minio`)을 연결하면 AWS_* 환경변수가 자동 주입된다.
나머지 값은 기본값을 쓰거나 노트북에서 os.environ으로 덮어쓴다.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def repo_root() -> Path:
    """저장소 루트 (data/, manifests/ 가 있는 디렉터리)."""
    here = Path(__file__).resolve()
    for p in [here, *here.parents]:
        if (p / "manifests").is_dir() and (p / "data").is_dir():
            return p
    return Path.cwd()


@dataclass
class Config:
    namespace: str = field(default_factory=lambda: _env("DEMO_NAMESPACE", "lora-demo"))

    # --- S3 (MinIO) : OpenShift AI Connection 이 주입하는 변수 이름을 그대로 사용 ---
    s3_endpoint: str = field(default_factory=lambda: _env("AWS_S3_ENDPOINT", "http://minio.lora-demo.svc.cluster.local:9000"))
    s3_access_key: str = field(default_factory=lambda: _env("AWS_ACCESS_KEY_ID", "minio"))
    s3_secret_key: str = field(default_factory=lambda: _env("AWS_SECRET_ACCESS_KEY", ""))
    s3_region: str = field(default_factory=lambda: _env("AWS_DEFAULT_REGION", "us-east-1"))
    bucket_models: str = field(default_factory=lambda: _env("BUCKET_MODELS", "models"))
    bucket_datasets: str = field(default_factory=lambda: _env("BUCKET_DATASETS", "datasets"))
    bucket_adapters: str = field(default_factory=lambda: _env("BUCKET_ADAPTERS", "lora-adapters"))
    bucket_results: str = field(default_factory=lambda: _env("BUCKET_RESULTS", "results"))

    # --- 모델 ---
    base_model_id: str = field(default_factory=lambda: _env("BASE_MODEL_ID", "Qwen/Qwen3-30B-A3B-Instruct-2507"))
    base_model_prefix: str = field(default_factory=lambda: _env("BASE_MODEL_PREFIX", "qwen3-30b-a3b-instruct-2507"))
    served_base_name: str = "base"

    # --- 서빙 (KServe RawDeployment) ---
    isvc_name: str = field(default_factory=lambda: _env("ISVC_NAME", "qwen3-moe"))
    vllm_url: str = field(default_factory=lambda: _env("VLLM_URL", ""))
    adapter_sync_url: str = field(default_factory=lambda: _env("ADAPTER_SYNC_URL", ""))
    router_url: str = field(default_factory=lambda: _env("ROUTER_URL", ""))
    vllm_api_key: str = field(default_factory=lambda: _env("VLLM_API_KEY", ""))

    # --- 이미지 (RHOAI 3.5 기준 digest, 필요 시 환경변수로 교체) ---
    vllm_image: str = field(default_factory=lambda: _env(
        "VLLM_IMAGE",
        "registry.redhat.io/rhaii/vllm-cuda-rhel9@sha256:4c2ac1728091ff8f6fbd83f01c014041f27fc9b30219d18f9c73abc3db9ddaa1"))
    training_image: str = field(default_factory=lambda: _env(
        "TRAINING_IMAGE",
        "registry.redhat.io/rhoai/odh-th-torch-cuda-py312-rhel9@sha256:6e5cdb309c3916b8887dbddb38eefc2844f16b1a143b05ef8ab103be945a6842"))
    python_image: str = field(default_factory=lambda: _env("PYTHON_IMAGE", "registry.access.redhat.com/ubi9/python-312:latest"))

    # --- GPU 노드 (기본: g6.48xlarge, L4 24GB × 8) ---
    # 가중치 bf16 약 61GB → 24GB L4 는 작업마다 4장 필요. 학습 4장 + 서빙 4장 = 8장.
    # g6e.12xlarge(L40S 48GB × 4)라면 GPU_NODE_LABEL=gpu-type=l40s TRAIN_GPUS=2 SERVE_TP=2 ANALYSIS_GPUS=2
    gpu_node_label: str = field(default_factory=lambda: _env("GPU_NODE_LABEL", "gpu-type=l4"))
    train_gpus: int = field(default_factory=lambda: int(_env("TRAIN_GPUS", "4")))
    serve_tp: int = field(default_factory=lambda: int(_env("SERVE_TP", "4")))
    analysis_gpus: int = field(default_factory=lambda: int(_env("ANALYSIS_GPUS", "4")))
    # vLLM 메모리 (L4 기준. L40S 면 0.90 / 256 / 512 로 올려도 됨)
    gpu_mem_util: float = field(default_factory=lambda: float(_env("GPU_MEM_UTIL", "0.95")))
    max_num_seqs: int = field(default_factory=lambda: int(_env("MAX_NUM_SEQS", "64")))
    cudagraph_max: int = field(default_factory=lambda: int(_env("CUDAGRAPH_MAX", "64")))

    # --- 프롬프트 ---
    ocp_system_prompt: str = "당신은 사내 OpenShift 장애 대응 도우미입니다."

    def __post_init__(self) -> None:
        svc = f"{self.isvc_name}-predictor.{self.namespace}.svc.cluster.local"
        if not self.vllm_url:
            # RHOAI 3.x 기본 rawDeploymentServiceConfig=Headless: 서비스 포트 매핑(80→8080)이 없으므로 컨테이너 포트로 직접 호출
            self.vllm_url = f"http://{svc}:8080"
        if not self.adapter_sync_url:
            self.adapter_sync_url = f"http://{self.isvc_name}-adapter-sync.{self.namespace}.svc.cluster.local:8090"
        if not self.router_url:
            self.router_url = f"http://adapter-router.{self.namespace}.svc.cluster.local:8000"

    @property
    def base_model_s3_uri(self) -> str:
        return f"s3://{self.bucket_models}/{self.base_model_prefix}"

    @property
    def gpu_node_selector(self) -> dict:
        k, v = self.gpu_node_label.split("=", 1)
        return {k: v}


CFG = Config()
