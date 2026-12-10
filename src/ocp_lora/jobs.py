"""클러스터 작업 정의: 모델 미러링 Job, LoRA 학습 PyTorchJob, expert 라우팅 분석 Job, 서빙 배포."""
from __future__ import annotations

from . import k8s
from .config import CFG

S3_ENV = [
    {"name": k, "valueFrom": {"secretKeyRef": {"name": "s3-minio", "key": k}}}
    for k in ("AWS_S3_ENDPOINT", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION")
]


def _common_env() -> list[dict]:
    return S3_ENV + [
        {"name": "BUCKET_MODELS", "value": CFG.bucket_models},
        {"name": "BUCKET_DATASETS", "value": CFG.bucket_datasets},
        {"name": "BUCKET_ADAPTERS", "value": CFG.bucket_adapters},
        {"name": "BUCKET_RESULTS", "value": CFG.bucket_results},
        {"name": "BASE_MODEL_ID", "value": CFG.base_model_id},
        {"name": "BASE_MODEL_PREFIX", "value": CFG.base_model_prefix},
        {"name": "HF_HOME", "value": "/work/hf_home"},
        {"name": "PYTHONUNBUFFERED", "value": "1"},
    ]


def _work_volume(size: str) -> dict:
    return {"name": "work", "ephemeral": {"volumeClaimTemplate": {"spec": {
        "accessModes": ["ReadWriteOnce"], "storageClassName": "gp3-csi", "resources": {"requests": {"storage": size}}}}}}


# ---------------------------------------------------------------- 모델 미러링
def mirror_model_job(name: str = "mirror-base-model") -> dict:
    k8s.repo_files_configmap("mirror-script", ["training/mirror_model.py"])
    return {
        "apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": name},
        "spec": {"backoffLimit": 1, "template": {"metadata": {"labels": {"job": name}}, "spec": {
            "restartPolicy": "Never",
            "containers": [{
                "name": "mirror", "image": CFG.training_image, "command": ["python", "/opt/app/mirror_model.py"],
                "env": _common_env() + [{"name": "MODEL_ID", "value": CFG.base_model_id},
                                        {"name": "MODEL_PREFIX", "value": CFG.base_model_prefix},
                                        {"name": "WORK", "value": "/work"}],
                "resources": {"requests": {"cpu": "2", "memory": "8Gi"}, "limits": {"cpu": "8", "memory": "16Gi"}},
                "volumeMounts": [{"name": "work", "mountPath": "/work"}, {"name": "app", "mountPath": "/opt/app"}],
            }],
            "volumes": [_work_volume("200Gi"), {"name": "app", "configMap": {"name": "mirror-script"}}],
        }}},
    }


# ---------------------------------------------------------------- LoRA 학습
def pytorchjob(name: str, args: list[str], gpus: int | None = None, memory: str = "160Gi", cpu: str = "16",
               disk: str = "200Gi") -> dict:
    """train_lora.py 를 실행하는 PyTorchJob (Master 1개, GPU 여러 장 + device_map=auto)."""
    k8s.repo_files_configmap("train-lora-script", ["training/train_lora.py"])
    gpus = gpus or CFG.train_gpus
    return {
        "apiVersion": "kubeflow.org/v1", "kind": "PyTorchJob", "metadata": {"name": name},
        "spec": {"runPolicy": {"cleanPodPolicy": "None"}, "pytorchReplicaSpecs": {"Master": {
            "replicas": 1, "restartPolicy": "Never",
            "template": {"metadata": {"labels": {"job": name}}, "spec": {
                "nodeSelector": CFG.gpu_node_selector,
                "tolerations": [{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}],
                "containers": [{
                    "name": "pytorch", "image": CFG.training_image,
                    "command": ["python", "/opt/app/train_lora.py"], "args": args,
                    "env": _common_env(),
                    "resources": {"requests": {"cpu": "8", "memory": "96Gi", "nvidia.com/gpu": gpus},
                                  "limits": {"cpu": cpu, "memory": memory, "nvidia.com/gpu": gpus}},
                    "volumeMounts": [{"name": "work", "mountPath": "/work"}, {"name": "app", "mountPath": "/opt/app"},
                                     {"name": "dshm", "mountPath": "/dev/shm"}],
                }],
                "volumes": [_work_volume(disk), {"name": "app", "configMap": {"name": "train-lora-script"}},
                            {"name": "dshm", "emptyDir": {"medium": "Memory", "sizeLimit": "16Gi"}}],
            }},
        }}},
    }


def train_args(adapter: str, version: str, dataset_key: str, num_samples: int = 0, epochs: float = 3,
               lora_r: int = 16, lora_alpha: int = 32, target: str = "attn,experts", lr: float = 1e-4,
               max_seq_len: int = 2048, extra: list[str] | None = None) -> list[str]:
    return [f"--adapter-name={adapter}", f"--version={version}", f"--dataset-key={dataset_key}",
            f"--num-samples={num_samples}", f"--epochs={epochs}", f"--lora-r={lora_r}", f"--lora-alpha={lora_alpha}",
            f"--target={target}", f"--lr={lr}", f"--max-seq-len={max_seq_len}"] + (extra or [])


def submit_training(name: str, args: list[str], **kw) -> None:
    k8s.apply(pytorchjob(name, args, **kw), recreate=True)


def wait_training(name: str, **kw) -> str:
    return k8s.wait_job("PyTorchJob", name, "kubeflow.org/v1",
                        log_selector=f"training.kubeflow.org/job-name={name}", **kw)


# ---------------------------------------------------------------- expert 라우팅 분석 (시나리오 2)
def expert_routing_job(name: str, adapters: dict[str, str], dataset_key: str = "mixed-eval/eval.jsonl", gpus: int | None = None) -> dict:
    """adapters={domain: "adapter/version"}. 결과: s3://results/expert-routing/<name>/counts.json"""
    k8s.repo_files_configmap("expert-routing-script", ["eval/expert_routing.py"])
    gpus = gpus or CFG.analysis_gpus
    return {
        "apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": name},
        "spec": {"backoffLimit": 0, "template": {"metadata": {"labels": {"job": name}}, "spec": {
            "restartPolicy": "Never", "nodeSelector": CFG.gpu_node_selector,
            "tolerations": [{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}],
            "containers": [{
                "name": "analyze", "image": CFG.training_image, "command": ["python", "/opt/app/expert_routing.py"],
                "args": ["--adapters=" + ",".join(f"{d}={ref}" for d, ref in adapters.items()), f"--dataset-key={dataset_key}", f"--out-prefix=expert-routing/{name}"],
                "env": _common_env(),
                "resources": {"requests": {"cpu": "8", "memory": "96Gi", "nvidia.com/gpu": gpus},
                              "limits": {"cpu": "16", "memory": "160Gi", "nvidia.com/gpu": gpus}},
                "volumeMounts": [{"name": "work", "mountPath": "/work"}, {"name": "app", "mountPath": "/opt/app"}],
            }],
            "volumes": [_work_volume("150Gi"), {"name": "app", "configMap": {"name": "expert-routing-script"}}],
        }}},
    }


# ---------------------------------------------------------------- 서빙
def deploy_serving(tp: int | None = None, max_loras: int = 2, max_lora_rank: int = 16, max_model_len: int = 8192,
                   autoload: dict[str, str] | None = None) -> None:
    """vLLM InferenceService + adapter-sync 사이드카 배포. autoload={served_name: s3_prefix}."""
    k8s.repo_files_configmap("adapter-sync-script", ["serving/adapter_sync.py"])
    key, val = CFG.gpu_node_label.split("=", 1)
    tp = tp or CFG.serve_tp
    objs = k8s.render_manifest(
        "serving/vllm-isvc.yaml", ISVC_NAME=CFG.isvc_name, VLLM_IMAGE=CFG.vllm_image, PYTHON_IMAGE=CFG.python_image,
        BASE_MODEL_URI=CFG.base_model_s3_uri, GPU_LABEL_KEY=key, GPU_LABEL_VALUE=val, TP=tp, MAX_LORAS=max_loras,
        MAX_LORA_RANK=max_lora_rank, MAX_MODEL_LEN=max_model_len,
        GPU_MEM_UTIL=CFG.gpu_mem_util, MAX_NUM_SEQS=CFG.max_num_seqs, CUDAGRAPH_MAX=CFG.cudagraph_max,
        AUTOLOAD=",".join(f"{k}={v}" for k, v in (autoload or {}).items()))
    k8s.apply(objs)


def wait_serving(timeout_s: int = 3600) -> bool:
    return k8s.wait_deployment_ready(f"serving.kserve.io/inferenceservice={CFG.isvc_name}", timeout_s=timeout_s,
                                     container="kserve-container")
