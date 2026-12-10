#!/bin/bash
# 기존 워커 MachineSet 을 복제해 GPU MachineSet 을 만든다 (클러스터 관리자 실행).
#   ./make_gpu_machineset.sh g6e.12xlarge us-east-1c l40s | oc apply -f -
# 재고 부족(InsufficientInstanceCapacity)이면 다른 AZ 로 다시 실행.
set -euo pipefail
TYPE=${1:-g6e.12xlarge}; AZ=${2:-us-east-1c}; LABEL=${3:-l40s}; DISK=${4:-500}
BASE=$(oc get machineset -n openshift-machine-api -o name | grep "worker-${AZ}$" | head -1)
INFRA=$(oc get infrastructure cluster -o jsonpath='{.status.infrastructureName}')
NAME="${INFRA}-worker-gpu-$(echo "$TYPE" | tr '.' '-')-${AZ}"
oc get "$BASE" -n openshift-machine-api -o json | jq --arg n "$NAME" --arg t "$TYPE" --arg l "$LABEL" --argjson d "$DISK" '
  del(.status, .metadata.uid, .metadata.resourceVersion, .metadata.creationTimestamp, .metadata.generation, .metadata.annotations, .metadata.managedFields)
  | .metadata.name=$n | .spec.replicas=1
  | .spec.selector.matchLabels["machine.openshift.io/cluster-api-machineset"]=$n
  | .spec.template.metadata.labels["machine.openshift.io/cluster-api-machineset"]=$n
  | .spec.template.spec.metadata.labels={"node-role.kubernetes.io/gpu":"","gpu-type":$l}
  | .spec.template.spec.providerSpec.value.instanceType=$t
  | .spec.template.spec.providerSpec.value.blockDevices[0].ebs.volumeSize=$d'
