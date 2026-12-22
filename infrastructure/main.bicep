// ══════════════════════════════════════════════════════════════════════════════
// main.bicep — AgenticAI Pro infrastructure
// Deploy: az deployment group create --resource-group <rg> --template-file infrastructure/main.bicep --parameters infrastructure/main.bicepparam
// ══════════════════════════════════════════════════════════════════════════════

@description('Azure region for all resources')
param location string = 'eastus'

@description('Unique suffix to avoid name collisions')
param suffix string

@description('Azure OpenAI model version for gpt-4o')
param gpt4oVersion string = '2024-11-20'

// ── Derived names ─────────────────────────────────────────────────────────────
var openaiName    = 'oai-${suffix}'
var searchName    = 'srch-${suffix}'
var storageName   = 'st${suffix}'
var acrName       = 'acr${suffix}'
var acaEnvName    = 'aca-env-${suffix}'
var acaAppName    = 'agenticai-api'
var containerName = 'documents'

// ── 1. Azure OpenAI ───────────────────────────────────────────────────────────
resource openai 'Microsoft.CognitiveServices/accounts@2023-05-01' = {
  name: openaiName
  location: location
  kind: 'OpenAI'
  sku: {
    name: 'S0'
  }
  properties: {
    publicNetworkAccess: 'Enabled'
  }
}

resource gpt4oDeployment 'Microsoft.CognitiveServices/accounts/deployments@2023-05-01' = {
  parent: openai
  name: 'gpt-4o'
  sku: {
    name: 'Standard'
    capacity: 10
  }
  properties: {
    model: {
      format: 'OpenAI'
      name: 'gpt-4o'
      version: gpt4oVersion
    }
  }
}

resource embeddingDeployment 'Microsoft.CognitiveServices/accounts/deployments@2023-05-01' = {
  parent: openai
  name: 'text-embedding-3-small'
  dependsOn: [gpt4oDeployment]
  sku: {
    name: 'Standard'
    capacity: 10
  }
  properties: {
    model: {
      format: 'OpenAI'
      name: 'text-embedding-3-small'
      version: '1'
    }
  }
}

// ── 2. Azure AI Search ────────────────────────────────────────────────────────
resource search 'Microsoft.Search/searchServices@2023-11-01' = {
  name: searchName
  location: location
  sku: {
    name: 'free'
  }
  properties: {
    replicaCount: 1
    partitionCount: 1
    publicNetworkAccess: 'Enabled'
  }
}

// ── 3. Azure Blob Storage ─────────────────────────────────────────────────────
resource storage 'Microsoft.Storage/storageAccounts@2023-01-01' = {
  name: storageName
  location: location
  sku: {
    name: 'Standard_LRS'
  }
  kind: 'StorageV2'
  properties: {
    accessTier: 'Hot'
    allowBlobPublicAccess: false
  }
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2023-01-01' = {
  parent: storage
  name: 'default'
}

resource docsContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-01-01' = {
  parent: blobService
  name: containerName
  properties: {
    publicAccess: 'None'
  }
}

// ── 4. Azure Container Registry ───────────────────────────────────────────────
resource acr 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: acrName
  location: location
  sku: {
    name: 'Basic'
  }
  properties: {
    adminUserEnabled: true
  }
}

// ── 5. Log Analytics (required by Container Apps) ────────────────────────────
resource logAnalytics 'Microsoft.OperationalInsights/workspaces@2022-10-01' = {
  name: 'log-${suffix}'
  location: location
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    retentionInDays: 30
  }
}

// ── 6. Azure Container Apps Environment ──────────────────────────────────────
resource acaEnv 'Microsoft.App/managedEnvironments@2023-05-01' = {
  name: acaEnvName
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logAnalytics.properties.customerId
        sharedKey: logAnalytics.listKeys().primarySharedKey
      }
    }
  }
}

// ── Outputs (used by deploy.sh to write .env) ─────────────────────────────────
output openaiEndpoint string = openai.properties.endpoint
output openaiKey string = openai.listKeys().key1
output searchEndpoint string = 'https://${search.name}.search.windows.net'
output searchKey string = search.listAdminKeys().primaryKey
output storageConnectionString string = 'DefaultEndpointsProtocol=https;AccountName=${storage.name};AccountKey=${storage.listKeys().keys[0].value};EndpointSuffix=core.windows.net'
output acrServer string = acr.properties.loginServer
output acrUser string = acr.name
output acrPassword string = acr.listCredentials().passwords[0].value
output acaEnvName string = acaEnv.name
output acaAppName string = acaAppName
output resourceGroup string = resourceGroup().name
