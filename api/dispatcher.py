"""Job dispatchers for GCP Cloud Batch Spot CPUs and deterministic CI testing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from worker.job_spec import JobSpec


@dataclass
class DispatchReceipt:
    batch_job_name: str
    payload: dict[str, Any]


class JobDispatcher(ABC):
    """Submits containerized worker.runner jobs to an execution backend."""

    @abstractmethod
    def submit(self, job_id: str, spec: JobSpec, spec_uri: str, store_uri: str) -> DispatchReceipt:
        ...

    @abstractmethod
    def cancel(self, batch_job_name: str) -> None:
        ...


class GCPCloudBatchDispatcher(JobDispatcher):
    """Dispatches Upside worker containers to GCP Cloud Batch Spot c3-highcpu VMs."""

    def __init__(
        self,
        project_id: str,
        region: str = "us-central1",
        image_uri: str = "us-central1-docker.pkg.dev/PROJECT/dynalab/dynalab-engine:latest",
        service_account_email: str = "",
        use_spot: bool = True,
        dry_run: bool = False,
    ):
        self.project_id = project_id
        self.region = region
        self.image_uri = image_uri
        self.service_account_email = service_account_email
        self.use_spot = use_spot
        self.dry_run = dry_run

    @staticmethod
    def _select_machine_type(n_replicas: int) -> str:
        # c3-highcpu provides high single-thread Intel Sapphire Rapids IPC + AVX2/AVX-512
        for vcpus in (4, 8, 16, 32, 44, 88):
            if n_replicas <= vcpus:
                return f"c3-highcpu-{vcpus}"
        return "c3-highcpu-88"

    def build_batch_job_dict(
        self, job_id: str, spec: JobSpec, spec_uri: str, store_uri: str
    ) -> dict[str, Any]:
        """Build a canonical GCP Batch v1 Job payload (testable without GCP credentials)."""
        vcpus = spec.n_replicas
        memory_mib = max(2048, vcpus * 256)
        machine_type = self._select_machine_type(vcpus)
        provisioning = "SPOT" if self.use_spot else "STANDARD"

        container_commands = [
            "python",
            "-m",
            "worker.runner",
            "--job-id",
            job_id,
            "--spec",
            "/tmp/job_spec.json",
            "--store",
            store_uri,
            "--work-dir",
            "/tmp/dynalab_work",
        ]

        # Pre-fetch spec.json from GCS via python helper before invoking worker.runner
        bootstrap_cmd = (
            "python -c "
            f"\"from pathlib import Path; from worker.storage import build_artifact_store; "
            f"build_artifact_store('{store_uri}').download_file('{spec_uri}', Path('/tmp/job_spec.json'))\" "
            f"&& {' '.join(container_commands)}"
        )

        allocation_policy: dict[str, Any] = {
            "instances": [
                {
                    "policy": {
                        "machineType": machine_type,
                        "provisioningModel": provisioning,
                    }
                }
            ]
        }
        if self.service_account_email:
            allocation_policy["serviceAccount"] = {"email": self.service_account_email}

        return {
            "taskGroups": [
                {
                    "taskCount": 1,
                    "parallelism": 1,
                    "taskSpec": {
                        "computeResource": {
                            "cpuMilli": vcpus * 1000,
                            "memoryMib": memory_mib,
                        },
                        "maxRetryCount": 5,
                        "lifecyclePolicies": [
                            {
                                "action": "RETRY_TASK",
                                "actionCondition": {"exitCodes": [50001]},  # GCP Spot preemption
                            }
                        ],
                        "runnables": [
                            {
                                "container": {
                                    "imageUri": self.image_uri,
                                    "entrypoint": "/bin/sh",
                                    "commands": ["-c", bootstrap_cmd],
                                }
                            }
                        ],
                    },
                }
            ],
            "allocationPolicy": allocation_policy,
            "logsPolicy": {"destination": "CLOUD_LOGGING"},
            "labels": {
                "app": "dynalab",
                "job_id": job_id.lower()[:63],
                "force_field": spec.force_field.replace(".", "_"),
            },
        }

    def submit(self, job_id: str, spec: JobSpec, spec_uri: str, store_uri: str) -> DispatchReceipt:
        batch_id = f"dynalab-{job_id[:24].lower()}"
        full_name = f"projects/{self.project_id}/locations/{self.region}/jobs/{batch_id}"
        payload = self.build_batch_job_dict(job_id, spec, spec_uri, store_uri)

        if not self.dry_run:
            from google.cloud import batch_v1

            client = batch_v1.BatchServiceClient()
            req = batch_v1.CreateJobRequest(
                parent=f"projects/{self.project_id}/locations/{self.region}",
                job_id=batch_id,
                job=batch_v1.Job.from_json(json_str := __import__("json").dumps(payload)),
            )
            created = client.create_job(request=req)
            full_name = created.name

        return DispatchReceipt(batch_job_name=full_name, payload=payload)

    def cancel(self, batch_job_name: str) -> None:
        if self.dry_run:
            return
        from google.cloud import batch_v1

        client = batch_v1.BatchServiceClient()
        client.delete_job(name=batch_job_name)


@dataclass
class InMemoryMockDispatcher(JobDispatcher):
    """Deterministic in-memory dispatcher recording all submitted/cancelled jobs for tests."""

    submitted: list[DispatchReceipt] = field(default_factory=list)
    cancelled: list[str] = field(default_factory=list)

    def submit(self, job_id: str, spec: JobSpec, spec_uri: str, store_uri: str) -> DispatchReceipt:
        gcp_builder = GCPCloudBatchDispatcher(project_id="test-project", dry_run=True)
        payload = gcp_builder.build_batch_job_dict(job_id, spec, spec_uri, store_uri)
        receipt = DispatchReceipt(
            batch_job_name=f"projects/test-project/locations/us-central1/jobs/dynalab-{job_id[:16]}",
            payload=payload,
        )
        self.submitted.append(receipt)
        return receipt

    def cancel(self, batch_job_name: str) -> None:
        self.cancelled.append(batch_job_name)
