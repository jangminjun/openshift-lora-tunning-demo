"""워크벤치에서 클러스터 리소스를 다루는 헬퍼 (kubernetes python client).

워크벤치 서비스 계정에 lora-demo 네임스페이스 edit 권한이 필요하다 (manifests/rbac/workbench-rbac.yaml).
"""
from __future__ import annotations

import re
import string
import time
from pathlib import Path

import yaml
from kubernetes import client, config, dynamic
from kubernetes.client.rest import ApiException

from .config import CFG, repo_root

_DYN = None


def _load():
    global _DYN
    if _DYN is None:
        try:
            config.load_incluster_config()
        except config.ConfigException:
            config.load_kube_config()
        _DYN = dynamic.DynamicClient(client.ApiClient())
    return _DYN


def core() -> client.CoreV1Api:
    _load()
    return client.CoreV1Api()


def render_manifest(rel_path: str, **vars) -> list[dict]:
    """manifests/ 아래 YAML 을 ${VAR} 치환 후 객체 목록으로."""
    text = (repo_root() / "manifests" / rel_path).read_text(encoding="utf-8")
    base = {"NAMESPACE": CFG.namespace}
    base.update({k: str(v) for k, v in vars.items()})
    missing = set(re.findall(r"\$\{(\w+)\}", text)) - set(base)
    if missing:
        raise KeyError(f"{rel_path}: 치환 변수 누락 {sorted(missing)}")
    text = string.Template(text).substitute(base)
    return [d for d in yaml.safe_load_all(text) if d]


def apply(objs: list[dict] | dict, namespace: str | None = None, recreate: bool = False) -> None:
    """create-or-replace. recreate=True 면 삭제 후 생성 (Job/PyTorchJob 재실행용)."""
    dyn = _load()
    for obj in objs if isinstance(objs, list) else [objs]:
        res = dyn.resources.get(api_version=obj["apiVersion"], kind=obj["kind"])
        ns = obj["metadata"].get("namespace") or (namespace or CFG.namespace if res.namespaced else None)
        if res.namespaced:
            obj["metadata"]["namespace"] = ns
        name = obj["metadata"]["name"]
        try:
            cur = res.get(name=name, namespace=ns)
            if recreate:
                res.delete(name=name, namespace=ns, body={"propagationPolicy": "Foreground"})
                _wait_gone(res, name, ns)
                res.create(body=obj, namespace=ns)
                print(f"recreated {obj['kind']}/{name}")
            else:
                obj["metadata"]["resourceVersion"] = cur.metadata.resourceVersion
                res.replace(body=obj, namespace=ns)
                print(f"updated {obj['kind']}/{name}")
        except ApiException as e:
            if e.status != 404:
                raise
            res.create(body=obj, namespace=ns)
            print(f"created {obj['kind']}/{name}")
        except dynamic.exceptions.NotFoundError:
            res.create(body=obj, namespace=ns)
            print(f"created {obj['kind']}/{name}")


def _wait_gone(res, name, ns, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            res.get(name=name, namespace=ns)
            time.sleep(3)
        except (ApiException, dynamic.exceptions.NotFoundError):
            return
    raise TimeoutError(f"{name} 삭제 대기 시간 초과")


def get(api_version: str, kind: str, name: str, namespace: str | None = None):
    res = _load().resources.get(api_version=api_version, kind=kind)
    try:
        return res.get(name=name, namespace=namespace or CFG.namespace).to_dict()
    except (ApiException, dynamic.exceptions.NotFoundError):
        return None


def repo_files_configmap(name: str, rel_paths: list[str]) -> None:
    root = repo_root()
    apply({"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": name},
           "data": {Path(p).name: (root / p).read_text(encoding="utf-8") for p in rel_paths}})


def pod_logs(selector: str, container: str | None = None, tail: int = 50, namespace: str | None = None) -> str:
    ns = namespace or CFG.namespace
    pods = core().list_namespaced_pod(ns, label_selector=selector).items
    if not pods:
        return "(파드 없음)"
    p = sorted(pods, key=lambda x: x.metadata.creation_timestamp)[-1]
    try:
        return core().read_namespaced_pod_log(p.metadata.name, ns, container=container, tail_lines=tail)
    except ApiException as e:
        return f"(로그 없음: {e.reason}) phase={p.status.phase}"


def wait_job(kind: str, name: str, api_version: str, timeout_s: int = 6 * 3600, poll_s: int = 30,
             log_selector: str | None = None, log_container: str | None = None) -> str:
    """Job / PyTorchJob 완료 대기. 진행 중 마지막 로그 몇 줄을 보여준다."""
    from IPython.display import clear_output
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        obj = get(api_version, kind, name) or {}
        st = obj.get("status") or {}
        conds = {c["type"]: c["status"] for c in st.get("conditions") or []}
        phase = ("Succeeded" if conds.get("Succeeded") == "True" or conds.get("Complete") == "True" else
                 "Failed" if conds.get("Failed") == "True" else "Running")
        clear_output(wait=True)
        print(f"[{int(time.time() - t0)}s] {kind}/{name}: {phase}")
        if log_selector:
            print(pod_logs(log_selector, log_container, tail=15))
        if phase in ("Succeeded", "Failed"):
            return phase
        time.sleep(poll_s)
    return "Timeout"


def wait_deployment_ready(selector: str, timeout_s: int = 3600, poll_s: int = 20, container: str | None = None) -> bool:
    from IPython.display import clear_output
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        pods = core().list_namespaced_pod(CFG.namespace, label_selector=selector).items
        ready = [p for p in pods if p.status.container_statuses and all(c.ready for c in p.status.container_statuses)]
        clear_output(wait=True)
        print(f"[{int(time.time() - t0)}s] pods={len(pods)} ready={len(ready)}")
        if pods:
            print(pod_logs(selector, container, tail=10))
        if ready:
            return True
        time.sleep(poll_s)
    return False
