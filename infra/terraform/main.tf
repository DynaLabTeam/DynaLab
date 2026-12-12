terraform {
  required_version = ">= 1.6.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.30"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

# Enable required GCP APIs
resource "google_project_service" "apis" {
  for_each = toset([
    "batch.googleapis.com",
    "compute.googleapis.com",
    "run.googleapis.com",
    "sqladmin.googleapis.com",
    "storage.googleapis.com",
    "artifactregistry.googleapis.com",
    "secretmanager.googleapis.com",
    "logging.googleapis.com",
  ])
  service            = each.value
  disable_on_destroy = false
}

# Artifact Registry for Podman/OCI images (dynalab-engine, dynalab-api)
resource "google_artifact_registry_repository" "dynalab" {
  location      = var.region
  repository_id = "dynalab"
  format        = "DOCKER"
  description   = "DynaLab OCI container images (engine worker + FastAPI control plane)"
  depends_on    = [google_project_service.apis]
}

# GCS bucket for .up inputs, chunked checkpoints, and content-addressed cache
resource "google_storage_bucket" "artifacts" {
  name                        = "${var.project_id}-dynalab-artifacts"
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = var.environment != "prod"

  lifecycle_rule {
    condition {
      age            = 30
      matches_prefix = ["jobs/"]
    }
    action {
      type          = "SetStorageClass"
      storage_class = "NEARLINE"
    }
  }

  depends_on = [google_project_service.apis]
}

# Least-privilege Service Accounts
resource "google_service_account" "api_sa" {
  account_id   = "dynalab-api"
  display_name = "DynaLab Cloud Run Control Plane"
}

resource "google_service_account" "worker_sa" {
  account_id   = "dynalab-batch-worker"
  display_name = "DynaLab Cloud Batch Spot Worker"
}

resource "google_project_iam_member" "api_batch_editor" {
  project = var.project_id
  role    = "roles/batch.jobsEditor"
  member  = "serviceAccount:${google_service_account.api_sa.email}"
}

resource "google_service_account_iam_member" "api_acts_as_worker" {
  service_account_id = google_service_account.worker_sa.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.api_sa.email}"
}

resource "google_storage_bucket_iam_member" "api_bucket_admin" {
  bucket = google_storage_bucket.artifacts.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.api_sa.email}"
}

resource "google_storage_bucket_iam_member" "worker_bucket_admin" {
  bucket = google_storage_bucket.artifacts.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.worker_sa.email}"
}

resource "google_project_iam_member" "worker_log_writer" {
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${google_service_account.worker_sa.email}"
}

# Cloud SQL PostgreSQL (Control Plane DB & Credit Ledger)
resource "google_sql_database_instance" "postgres" {
  name                = "dynalab-pg-${var.environment}"
  database_version    = "POSTGRES_16"
  region              = var.region
  deletion_protection = var.environment == "prod"

  settings {
    tier = var.db_tier
    backup_configuration {
      enabled                        = true
      point_in_time_recovery_enabled = var.environment == "prod"
    }
  }

  depends_on = [google_project_service.apis]
}

resource "google_sql_database" "dynalab" {
  name     = "dynalab"
  instance = google_sql_database_instance.postgres.name
}

# Cloud Run v2 Control Plane API (scale-to-zero)
resource "google_cloud_run_v2_service" "api" {
  name     = "dynalab-api-${var.environment}"
  location = var.region

  template {
    service_account = google_service_account.api_sa.email

    scaling {
      min_instance_count = var.environment == "prod" ? 1 : 0
      max_instance_count = 10
    }

    containers {
      image = var.api_image_uri

      env {
        name  = "GCP_PROJECT_ID"
        value = var.project_id
      }
      env {
        name  = "GCP_REGION"
        value = var.region
      }
      env {
        name  = "ARTIFACT_STORE_URI"
        value = "gs://${google_storage_bucket.artifacts.name}/runs"
      }
      env {
        name  = "DYNALAB_WORKER_IMAGE"
        value = var.worker_image_uri
      }
      env {
        name  = "BATCH_WORKER_SA"
        value = google_service_account.worker_sa.email
      }
      env {
        name  = "GCP_BATCH_DRY_RUN"
        value = "false"
      }
    }
  }

  depends_on = [google_project_service.apis]
}
