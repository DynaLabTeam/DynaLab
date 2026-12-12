variable "project_id" {
  type        = string
  description = "GCP Project ID"
}

variable "region" {
  type        = string
  default     = "us-central1"
  description = "Primary GCP region for Cloud Run, Cloud Batch Spot VMs, and GCS"
}

variable "environment" {
  type        = string
  default     = "staging"
  description = "Deployment environment (staging | prod)"
}

variable "db_tier" {
  type        = string
  default     = "db-f1-micro"
  description = "Cloud SQL PostgreSQL instance tier"
}

variable "api_image_uri" {
  type        = string
  description = "OCI image URI for the FastAPI control plane"
}

variable "worker_image_uri" {
  type        = string
  description = "OCI image URI for the Upside Cloud Batch Spot worker"
}
