output "api_url" {
  value       = google_cloud_run_v2_service.api.uri
  description = "Public Cloud Run URL of the DynaLab Control Plane API"
}

output "artifacts_bucket" {
  value       = google_storage_bucket.artifacts.name
  description = "GCS bucket storing .up configs, checkpoints, and cached ensembles"
}

output "artifact_registry_repo" {
  value       = google_artifact_registry_repository.dynalab.name
  description = "Artifact Registry repository for Podman/OCI container pushes"
}

output "worker_service_account" {
  value       = google_service_account.worker_sa.email
  description = "Service account email attached to Cloud Batch Spot worker VMs"
}
