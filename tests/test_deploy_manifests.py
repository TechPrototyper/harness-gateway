"""AP-19: the example deployment manifests keep the promises of DESIGN.md (b), "Betrieb".

The tests read ``deploy/`` only. They never talk to a cluster: rendering uses ``kustomize`` or the copy of it
inside ``kubectl`` (``kubectl kustomize`` makes no API call). Without either binary the rendered checks are skipped
and the raw files are still checked.
"""

from __future__ import annotations

import ipaddress
import os
import re
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
import yaml

from gateway.auth import TokenStore
from gateway.config import RESERVED_PORTS, Settings
from gateway.restricted_sources import load_restricted_sources
from gateway.state.crypto import generate_key_file, load_key_file
from tests.conftest import SYNTHETIC_RESTRICTED_SOURCES, write_restricted_sources

ROOT = Path(__file__).resolve().parent.parent
DEPLOY = ROOT / "deploy"
MANIFESTS = DEPLOY / "example" / "harness-gateway"
NAMESPACE = "llm"
TMP = "/" + "tmp"  # built, so that this file does not contain the forbidden path itself

#: Where the egress policy may lead (service name -> (pod labels, port)). Everything else is a violation.
ALLOWED_EGRESS = {
    "litellm": ({"app": "litellm"}, 4000),
    "knowledge-adapter": ({"app": "knowledge-adapter"}, 8300),
}
SECRET_NAMES = {"harness-gateway-tokens", "harness-gateway-state-key", "harness-gateway-restricted-sources"}


def _renderer() -> list[str] | None:
    if shutil.which("kustomize"):
        return ["kustomize", "build"]
    if shutil.which("kubectl"):
        return ["kubectl", "kustomize"]
    return None


def render(path: Path) -> list[dict[str, Any]]:
    command = _renderer()
    if command is None:
        pytest.skip("neither kustomize nor kubectl is installed")
    # a clean environment: no kubeconfig, so that nothing can reach a cluster even by accident
    env = {"PATH": os.environ["PATH"], "HOME": str(ROOT / "build"), "KUBECONFIG": os.devnull}
    result = subprocess.run([*command, str(path)], capture_output=True, text=True, env=env, check=False)
    assert result.returncode == 0, result.stderr
    return [doc for doc in yaml.safe_load_all(result.stdout) if doc]


@pytest.fixture(scope="module")
def rendered() -> list[dict[str, Any]]:
    return render(MANIFESTS)


def _raw_documents() -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []
    for name in ("deployment.yaml", "service.yaml", "networkpolicy.yaml"):
        docs.extend(d for d in yaml.safe_load_all((MANIFESTS / name).read_text(encoding="utf-8")) if d)
    return docs


@pytest.fixture(params=["raw", "rendered"])
def docs(request: pytest.FixtureRequest) -> list[dict[str, Any]]:
    return _raw_documents() if request.param == "raw" else request.getfixturevalue("rendered")


def of_kind(docs: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [d for d in docs if d["kind"] == kind]


def deployment(docs: list[dict[str, Any]]) -> dict[str, Any]:
    (found,) = of_kind(docs, "Deployment")
    return found


def pod_spec(docs: list[dict[str, Any]]) -> dict[str, Any]:
    return deployment(docs)["spec"]["template"]["spec"]


def container(docs: list[dict[str, Any]], name: str) -> dict[str, Any]:
    spec = pod_spec(docs)
    (found,) = [c for c in [*spec["containers"], *spec.get("initContainers", [])] if c["name"] == name]
    return found


# --------------------------------------------------------------------------- what is in the tree


#: Objects of the tree: since the ingress (single client endpoint over Traefik with an internal-CA certificate) also
#: Certificate and Ingress, as in the cluster repository.
KINDS = ["Certificate", "ConfigMap", "Deployment", "Ingress", "NetworkPolicy", "Service"]


def test_the_set_of_objects_is_exactly_deployment_service_policy_and_config(rendered):
    assert sorted(d["kind"] for d in rendered) == KINDS
    for doc in rendered:
        assert doc["metadata"]["namespace"] == NAMESPACE


def test_no_secret_object_and_no_storage_object_is_declared(rendered):
    kinds = {d["kind"] for d in rendered}
    assert kinds.isdisjoint({"Secret", "PersistentVolume", "PersistentVolumeClaim", "StorageClass", "StatefulSet", "Namespace"})
    for path in MANIFESTS.glob("*.yaml"):
        assert "kind: Secret" not in path.read_text(encoding="utf-8"), path.name


def test_volumes_are_config_secret_or_empty_dir_only(docs):
    for volume in pod_spec(docs)["volumes"]:
        kinds = set(volume) - {"name"}
        assert kinds <= {"configMap", "secret", "emptyDir"}, volume
        assert "persistentVolumeClaim" not in volume and "hostPath" not in volume


def test_state_is_an_empty_dir_decision_j7(docs):
    volumes = {v["name"]: v for v in pod_spec(docs)["volumes"]}
    assert "emptyDir" in volumes["data"]
    assert volumes["gw-secrets"]["emptyDir"]["medium"] == "Memory"


# --------------------------------------------------------------------------- the pod


def test_one_replica_with_a_surge_rollout(docs):
    dep = deployment(docs)
    assert dep["spec"]["replicas"] == 1
    assert "nodeSelector" not in pod_spec(docs), "the example is not bound to a node"
    strategy = dep["spec"]["strategy"]
    assert strategy["type"] == "RollingUpdate"
    assert strategy["rollingUpdate"] == {"maxSurge": 1, "maxUnavailable": 0}


def test_the_drain_time_is_measured_in_hours(docs):
    grace = pod_spec(docs)["terminationGracePeriodSeconds"]
    assert grace >= 2 * 3600, "DESIGN.md (b): the grace period is measured in hours, it is no cap"


def test_the_gateway_has_no_liveness_probe_and_a_draining_readiness_probe(docs):
    gateway = container(docs, "gateway")
    assert "livenessProbe" not in gateway, "a liveness restart would abort running streams"
    assert gateway["readinessProbe"]["httpGet"]["path"] == "/_gw/health"
    assert gateway["startupProbe"]["httpGet"]["path"] == "/_gw/health"
    for probe in ("livenessProbe",):
        assert probe not in container(docs, "pii")


def test_the_gateway_waits_for_the_endpoint_removal_before_it_drains(docs):
    command = container(docs, "gateway")["lifecycle"]["preStop"]["exec"]["command"]
    assert command[0] == "sleep" and 5 <= int(command[1]) <= 60


def test_containers_run_unprivileged_with_a_read_only_root(docs):
    spec = pod_spec(docs)
    assert spec["securityContext"]["runAsNonRoot"] is True and spec["securityContext"]["runAsUser"] == 10001
    assert spec["automountServiceAccountToken"] is False
    for name in ("gateway", "pii", "secrets-init"):
        context = container(docs, name)["securityContext"]
        assert context["allowPrivilegeEscalation"] is False
        assert context["readOnlyRootFilesystem"] is True
        assert context["capabilities"]["drop"] == ["ALL"]
    # the long-running containers get no capability at all
    for name in ("gateway", "pii"):
        assert not container(docs, name)["securityContext"]["capabilities"].get("add"), name
    # the only root container runs for a moment before the others and needs exactly two capabilities:
    # CHOWN for the owner 10001 and FOWNER, because `install` sets the mode after the chown (no longer root's file)
    init = container(docs, "secrets-init")["securityContext"]
    assert init["runAsUser"] == 0 and sorted(init["capabilities"]["add"]) == ["CHOWN", "FOWNER"]
    assert "secrets-init" in [c["name"] for c in pod_spec(docs)["initContainers"]][:1]


def test_pii_is_a_native_sidecar_on_loopback_without_a_port(docs):
    pii = container(docs, "pii")
    assert pii["restartPolicy"] == "Always"
    assert pii["command"] == ["python", "-m", "pii.service"]
    args = pii["args"]
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert "ports" not in pii, "the service has no authentication and must not be exposed"
    for probe in ("startupProbe", "readinessProbe"):
        assert "exec" in pii[probe], "the kubelet cannot reach a loopback listener with an HTTP probe"


def test_images_are_pinned_to_a_version_never_latest(docs):
    images = {c["image"] for c in [*pod_spec(docs)["containers"], *pod_spec(docs)["initContainers"]]}
    assert len(images) == 1, "gateway, pii and secrets-init run the same image"
    (image,) = images
    # raw files name a version, the rendered tree the digest from the kustomization (never a tag alone, never latest)
    assert re.fullmatch(re.escape("registry.example.internal/llm/harness-gateway") + r"(:\d+\.\d+\.\d+|@sha256:[0-9a-f]{64})", image), image
    assert not image.endswith(":latest")


def test_resources_are_explicit_and_small_on_a_full_node(docs):
    total_memory = 0
    for name in ("gateway", "pii", "secrets-init"):
        resources = container(docs, name)["resources"]
        assert {"cpu", "memory"} <= set(resources["requests"]) and {"cpu", "memory"} <= set(resources["limits"])
        if name != "secrets-init":
            total_memory += int(re.fullmatch(r"(\d+)Mi", resources["requests"]["memory"]).group(1))
    assert total_memory <= 512, "keep the pod small"


# --------------------------------------------------------------------------- environment = the gateway's own settings


def _gateway_env(docs: list[dict[str, Any]]) -> dict[str, str]:
    return {e["name"]: e["value"] for e in container(docs, "gateway")["env"]}


def test_the_environment_is_a_valid_gateway_configuration(docs):
    env = _gateway_env(docs)
    settings = Settings.from_env({k: v for k, v in env.items() if k.startswith("GATEWAY_")})
    assert settings.host == "0.0.0.0"
    assert settings.port == 8080 and settings.port not in RESERVED_PORTS
    assert settings.log_dir is None, "the log goes to stderr, where the cluster's log agent reads it"
    assert settings.restricted_sources_file == "/run/gw-secrets/restricted-sources.yaml"
    assert settings.service_key_secret is None, "cloud escalation stays off until J-2 is decided"
    assert settings.knowledge_url is None, "the injection is not hooked in yet (AP-10)"
    assert settings.engine_metrics_url is None
    assert settings.data_dir == "/var/lib/harness-gateway"


def test_no_setting_limits_a_read_a_client_or_the_tokens(docs):
    text = yaml.safe_dump(pod_spec(docs)).lower()
    for word in ("read_timeout", "client_timeout", "request_timeout", "max_tokens", "max_completion_tokens", "stall_kill"):
        assert word not in text, word


def test_nothing_lives_under_the_system_tmp_directory():
    pattern = re.compile(r"(?<![\w.])" + re.escape(TMP) + r"(?:/|\b)")
    offenders = [
        f"{path.relative_to(ROOT)}:{n}"
        for path in sorted(DEPLOY.rglob("*"))
        if path.is_file() and path.suffix in {".yaml", ".md", ""}
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert not offenders, offenders


def test_no_eval_proxy_port_appears_in_any_manifest():
    text = "\n".join(p.read_text(encoding="utf-8") for p in DEPLOY.rglob("*.yaml"))
    for port in RESERVED_PORTS:
        assert not re.search(rf"(?<!\d){port}(?!\d)", text), port


def test_the_policy_in_the_config_map_grants_no_rights(rendered):
    (config,) = of_kind(rendered, "ConfigMap")
    from gateway.config import parse_policy_text

    policy = parse_policy_text(config["data"]["policy.yaml"], "configmap")
    assert policy.version == 1
    for name, client in policy.clients.items():
        assert not client.cloud_permitted() and not client.external_fetch_permitted(), name
        assert client.token_secret is None and not client.abliterated_model, name
    # the two agents with tools end destructive loops (docs/loop-waechter.md); everybody else only observes
    assert {n for n, c in policy.clients.items() if c.loopguard.mode == "enforce"} == {"codeagent", "hermes-gateway"}


def test_the_config_map_name_follows_the_content_so_a_change_rolls_the_pod(rendered):
    (config,) = of_kind(rendered, "ConfigMap")
    assert re.fullmatch(r"harness-gateway-policy-[a-z0-9]{10}", config["metadata"]["name"])
    volumes = {v["name"]: v for v in pod_spec(rendered)["volumes"]}
    assert volumes["policy"]["configMap"]["name"] == config["metadata"]["name"]


# --------------------------------------------------------------------------- the network


def _egress_rules(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    (policy,) = of_kind(docs, "NetworkPolicy")
    assert policy["spec"]["policyTypes"] == ["Egress"]
    assert policy["spec"]["podSelector"] == {"matchLabels": {"app": "harness-gateway"}}
    return policy["spec"]["egress"]


def test_egress_leads_only_to_the_named_local_targets(docs):
    rules = _egress_rules(docs)
    for rule in rules:
        assert rule.get("ports"), "a rule without ports would open every port"
        assert len(rule["to"]) == 1, "one peer per rule"
        peer = rule["to"][0]
        assert set(peer) == {"namespaceSelector", "podSelector"}, "no ipBlock, no namespace-wide or pod-less peer"
        for port in rule["ports"]:
            assert port["protocol"] in {"TCP", "UDP"} and isinstance(port["port"], int)
    assert len(rules) == 3
    dns = rules[0]
    assert dns["to"][0]["podSelector"]["matchLabels"] == {"k8s-app": "kube-dns"}
    assert sorted(p["port"] for p in dns["ports"]) == [53, 53]
    targets = {tuple(sorted(r["to"][0]["podSelector"]["matchLabels"].items())): [p["port"] for p in r["ports"]] for r in rules[1:]}
    assert targets == {
        tuple(labels.items()): [port] for labels, port in ALLOWED_EGRESS.values()
    }
    for rule in rules[1:]:
        assert rule["to"][0]["namespaceSelector"]["matchLabels"]["kubernetes.io/metadata.name"] == NAMESPACE


def test_there_is_no_way_out_to_an_address_range(docs):
    text = yaml.safe_dump(_egress_rules(docs))
    assert "ipBlock" not in text and "cidr" not in text and "0.0.0.0/0" not in text
    assert "except" not in text


def test_every_url_in_the_environment_points_at_an_allowed_target(docs):
    env = _gateway_env(docs)
    urls = {k: v for k, v in env.items() if k.endswith("_URL")}
    assert urls, "the upstream is configured"
    allowed_hosts = {f"{name}.{NAMESPACE}.svc.cluster.local": port for name, (_labels, port) in ALLOWED_EGRESS.items()}
    for key, value in urls.items():
        parts = urlsplit(value)
        host = parts.hostname or ""
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
        if loopback:  # the pii sidecar in the same pod
            assert parts.port == 8765, key
            continue
        assert host in allowed_hosts and parts.port == allowed_hosts[host], (key, value)


def test_the_service_is_cluster_internal_and_matches_the_pod(docs):
    (service,) = of_kind(docs, "Service")
    assert service["spec"]["type"] == "ClusterIP"
    assert service["spec"]["selector"] == {"app": "harness-gateway"}
    (port,) = service["spec"]["ports"]
    assert port["port"] == 8080 and port["targetPort"] == "http"
    ports = {p["name"]: p["containerPort"] for p in container(docs, "gateway")["ports"]}
    assert ports == {"http": 8080}


def test_the_stall_rule_names_engine_jobs():
    document = yaml.safe_load((DEPLOY / "alerts" / "gateway-rules.yaml").read_text(encoding="utf-8"))
    (stall,) = [r for r in document["groups"][0]["rules"] if r["alert"] == "GatewayStall"]
    (regex,) = re.findall(r'job=~"([^"]+)"', stall["expr"])
    jobs = regex.split("|")
    # placeholders for the engine jobs of one's own scrape configuration
    assert jobs and all(job for job in jobs)


# --------------------------------------------------------------------------- secrets


def test_secret_volumes_are_private_and_only_the_restricted_sources_are_mandatory(docs):
    secrets = {v["name"]: v["secret"] for v in pod_spec(docs)["volumes"] if "secret" in v}
    assert {s["secretName"] for s in secrets.values()} == SECRET_NAMES
    for volume in secrets.values():
        assert volume["defaultMode"] in (0o400, 256)
    assert secrets["restricted-sources-src"]["optional"] is False
    assert secrets["tokens-src"]["optional"] is True and secrets["state-key-src"]["optional"] is True


def test_the_service_key_of_the_cloud_models_is_not_mounted_yet(docs):
    text = yaml.safe_dump(pod_spec(docs))
    assert "gateway-service-key" not in text


def _init_script(docs: list[dict[str, Any]]) -> str:
    (script,) = container(docs, "secrets-init")["args"]
    return script


def test_the_init_script_is_valid_shell(docs, tmp_path):
    path = tmp_path / "init.sh"
    path.write_text(_init_script(docs), encoding="utf-8")
    result = subprocess.run(["sh", "-n", str(path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_the_copied_secrets_are_accepted_by_the_gateway(docs, tmp_path):
    """Run the init script on a scratch tree: its output must satisfy the gateway's own file checks."""
    src, dst = tmp_path / "src", tmp_path / "run"
    (src / "tokens").mkdir(parents=True)
    (src / "state-key").mkdir()
    (src / "restricted-sources").mkdir()
    token = "t" * 40
    (src / "tokens" / "client-token").write_text(token + "\n", encoding="utf-8")
    key_probe = tmp_path / "probe-key"
    generate_key_file(key_probe)
    (src / "state-key" / "state-key").write_text(key_probe.read_text(encoding="ascii"), encoding="ascii")
    (src / "restricted-sources" / "restricted-sources.yaml").write_text(SYNTHETIC_RESTRICTED_SOURCES, encoding="utf-8")
    for path in (src / "tokens" / "client-token", src / "state-key" / "state-key", src / "restricted-sources" / "restricted-sources.yaml"):
        path.chmod(0o444)  # what a secret volume looks like to a non-owner: readable by everybody

    script = (
        _init_script(docs)
        .replace("/src/", f"{src}/")
        .replace("/run/gw-secrets", str(dst))
        .replace("-o 10001 -g 10001", f"-o {os.getuid()} -g {os.getgid()}")
    )
    result = subprocess.run(["sh", "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr

    for path in (dst / "tokens" / "client-token", dst / "state-key", dst / "restricted-sources.yaml"):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, path
    assert TokenStore(dst / "tokens").verify("client-token", token)
    assert len(load_key_file(dst / "state-key")) == 32
    restricted = load_restricted_sources(str(dst / "restricted-sources.yaml"))
    assert not restricted.fail_closed, restricted.status


def test_the_init_script_fails_when_the_restricted_sources_are_missing(docs, tmp_path):
    for sub in ("tokens", "state-key", "restricted-sources"):
        (tmp_path / "src" / sub).mkdir(parents=True)
    script = (
        _init_script(docs)
        .replace("/src/", f"{tmp_path / 'src'}/")
        .replace("/run/gw-secrets", str(tmp_path / "run"))
        .replace("-o 10001 -g 10001", f"-o {os.getuid()} -g {os.getgid()}")
    )
    result = subprocess.run(["sh", "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode != 0


def test_a_world_readable_secret_would_not_have_been_accepted(tmp_path):
    """The reason for the init container: the same files as a plain secret mount are refused (fail closed)."""
    path = write_restricted_sources(tmp_path, mode=0o640)
    assert load_restricted_sources(str(path)).fail_closed


# --------------------------------------------------------------------------- the image
# Dockerfile, Sperrdatei, Prüfskript, Bau im Cluster: tests/test_image.py
