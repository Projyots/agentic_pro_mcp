#!/usr/bin/env bash
# ══════════════════════════════════════════════════════════════════════════════
# deploy.sh — Build Docker image, push to ACR, deploy to Azure Container Apps
# Usage:  bash infrastructure/deploy.sh
# Prereq: .env file exists (run provision.sh first)
# ══════════════════════════════════════════════════════════════════════════════
set -euo pipefail

# Load .env
if [ ! -f .env ]; then
  echo "ERROR: .env file not found. Run provision.sh first."
  exit 1
fi
source .env

IMAGE_TAG="${ACR_SERVER}/${ACA_APP_NAME}:latest"

echo "═══════════════════════════════════════════════════════════════"
echo " AgenticAI Pro — Build & Deploy"
echo " Image  : $IMAGE_TAG"
echo " ACA App: $ACA_APP_NAME"
echo "═══════════════════════════════════════════════════════════════"

# ── 1 & 2. Build and push using ACR Build (no local Docker needed) ────────────
echo "[1/4] Building and pushing image via ACR Build (cloud build)..."
az acr build \
  --registry "$ACR_USER" \
  --image "${ACA_APP_NAME}:latest" \
  --file Dockerfile \
  . 2>&1

# ── 3. Deploy / update Container App ─────────────────────────────────────────
echo "[2/4] Deploying to Azure Container Apps..."
az containerapp create \
  --name "$ACA_APP_NAME" \
  --resource-group "$RESOURCE_GROUP" \
  --environment "$ACA_ENV_NAME" \
  --image "$IMAGE_TAG" \
  --registry-server "$ACR_SERVER" \
  --registry-username "$ACR_USER" \
  --registry-password "$ACR_PASS" \
  --target-port 8000 \
  --ingress external \
  --min-replicas 1 \
  --max-replicas 3 \
  --cpu 1.0 \
  --memory 2.0Gi \
  --env-vars \
    AZURE_OPENAI_ENDPOINT="$AZURE_OPENAI_ENDPOINT" \
    AZURE_OPENAI_API_KEY="secretref:openai-key" \
    AZURE_OPENAI_API_VERSION="$AZURE_OPENAI_API_VERSION" \
    AZURE_OPENAI_CHAT_DEPLOYMENT="$AZURE_OPENAI_CHAT_DEPLOYMENT" \
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT="$AZURE_OPENAI_EMBEDDING_DEPLOYMENT" \
    AZURE_SEARCH_ENDPOINT="$AZURE_SEARCH_ENDPOINT" \
    AZURE_SEARCH_API_KEY="secretref:search-key" \
    AZURE_SEARCH_INDEX_NAME="$AZURE_SEARCH_INDEX_NAME" \
    AZURE_STORAGE_CONNECTION_STRING="secretref:storage-conn" \
    APP_ENV="production" \
    LOG_LEVEL="INFO" \
  --secrets \
    "openai-key=${AZURE_OPENAI_API_KEY}" \
    "search-key=${AZURE_SEARCH_API_KEY}" \
    "storage-conn=${AZURE_STORAGE_CONNECTION_STRING}" \
  --output none 2>/dev/null || \
az containerapp update \
  --name "$ACA_APP_NAME" \
  --resource-group "$RESOURCE_GROUP" \
  --image "$IMAGE_TAG" \
  --output none

# ── 4. Get public URL ─────────────────────────────────────────────────────────
echo "[3/4] Retrieving public endpoint..."
FQDN=$(az containerapp show \
  --name "$ACA_APP_NAME" \
  --resource-group "$RESOURCE_GROUP" \
  --query "properties.configuration.ingress.fqdn" -o tsv)

PUBLIC_URL="https://${FQDN}"

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo " ✅  Deployment complete!"
echo ""
echo " Public endpoint : $PUBLIC_URL"
echo " Health check    : $PUBLIC_URL/api/v1/health"
echo " API docs        : $PUBLIC_URL/docs"
echo ""
echo " Test it:"
echo "   curl -X POST $PUBLIC_URL/api/v1/chat \\"
echo "     -H 'Content-Type: application/json' \\"
echo "     -d '{\"message\": \"What is the vacation policy?\"}'"
echo "═══════════════════════════════════════════════════════════════"

# Append public URL to .env
echo "" >> .env
echo "PUBLIC_URL=${PUBLIC_URL}" >> .env
